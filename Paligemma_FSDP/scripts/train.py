import torch.distributed as dist
import datetime
dist.init_process_group('nccl', timeout=datetime.timedelta(seconds=7200))
if dist.get_rank() == 0:
    try:
        from runtime_environment_manager import RuntimeEnvironmentManager
        RuntimeEnvironmentManager().run_pre_exec_script("./configure-pip.sh")
        RuntimeEnvironmentManager().bootstrap("train_requirements.txt", "3.11")
    except ImportError:
        raise ImportError('Artifactory setup error')
dist.barrier()

"""Train lib function."""
import functools
import numpy as np
import torch
import torch.sagemaker as tsm
import torch.utils.data

import transformers

from torch import optim
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision, ShardingStrategy
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.utils.data.distributed import DistributedSampler
from torch.optim.lr_scheduler import StepLR, CosineAnnealingLR

from CORD_dataset import CORDDataset
from arguments import parse_args
from utils import format_metrics_to_gb

from transformers import PaliGemmaForConditionalGeneration
from transformers.models.gemma.modeling_gemma import GemmaDecoderLayer
import os
import gc


def validation(model, rank, world_size, val_loader):
    model.eval()
    local_rank = int(os.environ['LOCAL_RANK'])
    fsdp_loss = torch.zeros(3).to(local_rank)

    with torch.inference_mode():
        for input_ids, token_type_ids, attention_mask, pixel_values, labels in val_loader:
            input_ids = torch.squeeze(input_ids, 1).to(local_rank)
            attention_mask = torch.squeeze(attention_mask, 1).to(local_rank)
            token_type_ids = torch.squeeze(token_type_ids, 1).to(local_rank)
            pixel_values = torch.squeeze(pixel_values, 1).to(local_rank)
            labels = torch.squeeze(labels, 1).to(local_rank)
            output = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                pixel_values=pixel_values,
                labels=labels)
            fsdp_loss[0] += output["loss"].item()  # sum up batch loss
            fsdp_loss[1] += pixel_values.shape[0]

    dist.all_reduce(fsdp_loss, op=dist.ReduceOp.SUM)
    val_loss = fsdp_loss[0] / fsdp_loss[1]
    if rank == 0:
        print(f"Validation Loss: {val_loss:.4f}")
    return val_loss


def generate_prediction(args, model, processor, data_loader, rank):
    predictions_list, labels_list = eval_generate_model(
            model,
            data_loader,
            args.max_new_tokens
    )
    #list_length = (len(data_loader.dataset)
    #               - len(data_loader.dataset)
    #               % (dist.get_world_size()*args.val_batch_size))
    list_length = dist.get_world_size() * predictions_list.shape[0]
    all_predictions = torch.zeros(
        list_length, args.max_new_tokens,
        dtype=predictions_list.dtype,
        device='cuda',
        requires_grad=False)
    all_labels = torch.zeros(list_length, 512,
                             dtype=labels_list.dtype,
                             device='cuda',
                             requires_grad=False)
    """if rank == 0:
        print(f'world size: {dist.get_world_size()}')
        print(f'batch size: {args.val_batch_size}')
        print(f'len dataset: {len(data_loader.dataset)}')
        print(f'all_predictions size: {all_predictions.shape}')
        print(f'predictions_list size: {predictions_list.shape}')"""
    predictions_list = predictions_list.contiguous().to_dense()
    labels_list = labels_list.contiguous().to_dense()
    predictions_list = predictions_list.to('cuda')
    labels_list = labels_list.to('cuda')
    dist.all_gather_into_tensor(all_predictions, predictions_list)
    dist.all_gather_into_tensor(all_labels, labels_list)
    predictions_list.to('cpu')
    labels_list.to('cpu')
    del predictions_list
    del labels_list
    if rank == 0:
        all_predictions = processor.batch_decode(all_predictions, skip_special_tokens=True)
        # Replace -100 to pad token in label ids
        all_labels = all_labels.cpu()
        all_labels = np.where(all_labels != -100, all_labels, processor.tokenizer.pad_token_id)
        all_labels = processor.batch_decode(all_labels, skip_special_tokens=True)
        for pred, label in zip(all_predictions, all_labels):
            print(f'Labels: {label}')
            print(f'Predictions: {pred}')
    del all_predictions
    del all_labels
    gc.collect()  # Collect the garbage
    torch.cuda.empty_cache()
    gc.collect()
    dist.barrier()  # Wait rank 0 to finish validation


def eval_generate_model(model, data_loader, max_new_tokens):

    with dist.fsdp.FullyShardedDataParallel.summon_full_params(
        model,
        writeback=False,  # Discard modification after context manager
        #rank0_only=True,  # Just the first rank for the moment
    ):
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):  # This should prevent error with dtype in flash_attn
            with torch.inference_mode():  # and torch.no_grad():
                predictions_list = None
                labels_list = None
                for batch_idx, input_data in enumerate(data_loader):
                    input_ids, _, attention_mask, pixel_values, labels = input_data
                    device = torch.device(dist.get_rank())
                    input_ids = torch.squeeze(input_ids, 1).to(device)
                    attention_mask = torch.squeeze(attention_mask, 1).to(device)
                    pixel_values = torch.squeeze(pixel_values, 1).to(device)

                    generated_ids = model.generate(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        pixel_values=pixel_values,
                        max_new_tokens=max_new_tokens,
                        num_beams=1,
                        do_sample=False
                    )
                    prediction_ids = generated_ids[:, input_ids.size(1):]
                    labels = torch.squeeze(labels, 1)
                    # Aggregate tensors for all batches
                    if labels_list is None:
                        predictions_list = prediction_ids
                        labels_list = labels
                    else:
                        predictions_list = torch.cat((predictions_list, prediction_ids), dim=0)
                        labels_list = torch.cat((labels_list, labels), dim=0)
    return predictions_list, labels_list


def train(args, model, rank, world_size, train_loader, optimizer, epoch, sampler=None):
    model.train()
    local_rank = int(os.environ['LOCAL_RANK'])
    fsdp_loss = torch.zeros(2).to(local_rank)

    if sampler:
        sampler.set_epoch(epoch)
    for input_ids, token_type_ids, attention_mask, pixel_values, labels in train_loader:
        input_ids = torch.squeeze(input_ids, 1).to(local_rank)
        attention_mask = torch.squeeze(attention_mask, 1).to(local_rank)
        token_type_ids = torch.squeeze(token_type_ids, 1).to(local_rank)
        pixel_values = torch.squeeze(pixel_values, 1).to(local_rank)
        labels = torch.squeeze(labels, 1).to(local_rank)
        optimizer.zero_grad()
        output = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                pixel_values=pixel_values,
                labels=labels)
        loss = output["loss"]
        loss.backward()
        optimizer.step()
        fsdp_loss[0] += loss.item()
        fsdp_loss[1] += pixel_values.shape[0]

    dist.all_reduce(fsdp_loss, op=dist.ReduceOp.SUM)
    torch.cuda.empty_cache()
    train_accuracy = fsdp_loss[0] / fsdp_loss[1]

    if rank == 0:
        print(
                f"Train Epoch: {epoch}, Loss: {train_accuracy:.4f}"
            )
    return train_accuracy


if __name__ == "__main__":
    args, _ = parse_args()
    local_rank = int(os.environ['LOCAL_RANK'])
    rank = int(os.environ['RANK'])
    world_size = int(os.environ['WORLD_SIZE'])

    tsm.init()

    model = PaliGemmaForConditionalGeneration.from_pretrained(
        args.hf_pretrained_model_name_or_dir,
        attn_implementation="flash_attention_2",
        torch_dtype=torch.bfloat16,
        #revision="bfloat16",
        local_files_only=True,
    )
    for param in model.vision_tower.parameters():
        param.requires_grad = False
    for param in model.multi_modal_projector.parameters():
        param.requires_grad = False

    processor = transformers.AutoProcessor.from_pretrained(args.hf_pretrained_model_name_or_dir)

    train_dataset = CORDDataset(
        input_paths=args.training_dir,
        processor=processor,
        max_sequence_length=256,
        split='train',
        sort_json_key=True,
        prompt=f'<{args.prompt}>',
        dtype='bfloat16',
    )
    val_dataset = CORDDataset(
        input_paths=args.training_dir,
        processor=processor,
        max_sequence_length=256,
        split='test',
        sort_json_key=True,
        prompt=f'<{args.prompt}>',
        dtype='bfloat16',
    )

    sampler1 = DistributedSampler(train_dataset, rank=rank, num_replicas=world_size, shuffle=True)
    sampler2 = DistributedSampler(val_dataset, rank=rank, num_replicas=world_size)

    train_kwargs = {'batch_size': args.train_batch_size, 'sampler': sampler1}
    test_kwargs = {'batch_size': args.val_batch_size, 'sampler': sampler2}
    cuda_kwargs = {'num_workers': 2,
                   'pin_memory': True,
                   'shuffle': False}
    train_kwargs.update(cuda_kwargs)
    test_kwargs.update(cuda_kwargs)

    train_loader = torch.utils.data.DataLoader(train_dataset, **train_kwargs)
    val_loader = torch.utils.data.DataLoader(val_dataset, **test_kwargs)

    transformer_layer = GemmaDecoderLayer

    gemma_auto_wrap_policy = functools.partial(
        transformer_auto_wrap_policy,
        transformer_layer_cls={
            transformer_layer,
        },
    )

    torch.cuda.set_device(local_rank)

    bfSixteen = MixedPrecision(
        param_dtype=torch.bfloat16,
        # Gradient communication precision.
        reduce_dtype=torch.bfloat16,
        # Buffer precision.
        buffer_dtype=torch.bfloat16,
    )

    model = FSDP(
        model,
        auto_wrap_policy=gemma_auto_wrap_policy,
        mixed_precision=bfSixteen,
        use_orig_params=True,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        device_id=torch.cuda.current_device(),
        #ignored_states=[param for param in model.parameters() if not param.requires_grad],  # Could be used to ignore the vision param
    )

    optimizer = optim.SGD(model.parameters(), lr=args.lr)
    max_steps = len(train_loader.dataset) // (world_size * args.train_batch_size)
    scheduler = CosineAnnealingLR(optimizer, T_max=max_steps)
    #scheduler = StepLR(optimizer, step_size=1, gamma=0.9)

    if rank == 0 and args.enable_memory_profiling:
        mem_alloc_tracker = []
        mem_reserved_tracker = []

    for epoch in range(1, args.epochs + 1):
        train_accuracy = train(args, model, rank, world_size, train_loader, optimizer, epoch, sampler=sampler1)
        curr_val_loss = validation(model, rank, world_size, val_loader)
        scheduler.step()

        if rank == 0:
            if args.enable_memory_profiling:
                mem_alloc_tracker.append(
                    format_metrics_to_gb(torch.cuda.memory_allocated())
                )
                mem_reserved_tracker.append(
                    format_metrics_to_gb(torch.cuda.memory_reserved())
                )
                print(f'Memory allocated: {mem_alloc_tracker[-1]}GB - Memory reserved: {mem_reserved_tracker[-1]}GB')
    generate_prediction(args, model, processor, val_loader, rank)
    dist.barrier()
    dist.destroy_process_group()