"""
Links for Pytorch and AWS FSDP:
https://pytorch.org/tutorials/intermediate/FSDP_tutorial.html
https://sagemaker.readthedocs.io/en/stable/frameworks/pytorch/using_pytorch.html
https://aws.amazon.com/blogs/machine-learning/amazon-sagemaker-model-parallel-library-now-accelerates-pytorch-fsdp-workloads-by-up-to-20/
https://docs.aws.amazon.com/sagemaker/latest/dg/model-parallel-use-api-v2.html
"""


import functools
import argparse
import os
import torch
import json
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoProcessor
import torch.optim as optim
import numpy as np
#from torchvision.transforms import v2
import logging
from torchvision.transforms.functional import pil_to_tensor

from torch.optim.lr_scheduler import StepLR

import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
#from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
#from torch.distributed.fsdp.fully_sharded_data_parallel import (
#    CPUOffload,
#    BackwardPrefetch,
#)
from torch.distributed.fsdp.wrap import (
    size_based_auto_wrap_policy,
    enable_wrap,
    wrap,
)

#import torch.sagemaker as tsm # Sagemaker model parallel lib but for V2 (only supported by p3 and p4 machine)
#tsm.init()

INPUT_PATH_DATASET = 'Data/'
OUTPUT_PATH_MODEL = 'Data/Output/model'
OUTPUT_PATH_LOG = 'Data/Output/log'


def setup_logger(name, formatter, log_file, level=logging.INFO):
    handler = logging.FileHandler(log_file)        
    handler.setFormatter(formatter)

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.addHandler(handler)

    return logger

# first file logger
formatter = logging.Formatter('LOG : %(asctime)s : %(message)s')
logger = setup_logger(
    'global_log',
    formatter,
    "{}/phi35_finetune.log".format(OUTPUT_PATH_LOG)
)
logger.addHandler(logging.StreamHandler())

# second file logger
metric_formatter = logging.Formatter('%(message)s')
metric_logger = setup_logger(
    'metric_logger',
    metric_formatter,
    "{}/phi35_finetune_metric.log".format(OUTPUT_PATH_LOG)
)


# GPU Helpers
from pynvml import *

def print_gpu_utilization(message=None):
    nvmlInit()
    memory_use = []
    for gpunum in range(nvmlDeviceGetCount()):
        handle = nvmlDeviceGetHandleByIndex(gpunum)
        info = nvmlDeviceGetMemoryInfo(handle)
        memory_use.append(f'{gpunum} - {info.used//1024**2} MB')
    logger.info(f"{message}GPU memory occupied: {', '.join(memory_use)}.")

def setup(rank, world_size):
    # Normally sagemaker sets them for us: https://sagemaker.readthedocs.io/en/stable/frameworks/pytorch/using_pytorch.html
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '29500'

    # initialize the process group
    dist.init_process_group("nccl", rank=rank, world_size=world_size)

def cleanup():
    dist.destroy_process_group()

def load_dataset(split_ratio: float, seed: int):
    from datasets import load_dataset
    # Load dataset
    dataset = load_dataset("imagefolder", data_dir=INPUT_PATH_DATASET)#, split='train')

    logger.info(f"Train dataset has {len(dataset['train'])} images")
    logger.info(f"Test dataset has {len(dataset['test'])} images")
    logger.info(f"Dataset features are: {dataset['train'].features.keys()}")
    
    #split_dataset = dataset.train_test_split(test_size=split_ratio, seed=seed)
    return dataset
    
class Dataset(Dataset):
    def __init__(
        self, 
        data, 
        tokenizer,
        max_length,
        eval_mode = False,
        transform=None
    ): #image_size):
        
        self.data = data
        self.tokenizer = tokenizer
        self.tokenizer.padding_side = 'left'  # Set padding side to left
        self.max_length = max_length
        self.eval = eval_mode
        self.transform = transform
        self.doc_type = 'type'
        
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        # Get the row at the given index
        sample = self.data[idx]
        fields_text = sample['text']
        
        # Create the text input for the model
        prompt = f"<|user|>\n<|image_1|>\nDescribe the fields of interest in this {self.doc_type} document.<|end|>\n<|assistant|>\n"
        fields_str = [f'<{k}>{fields_text[k]}' for k in fields_text.keys()]
        labels = f"{''.join(fields_str)}<|end|>"
        if not self.eval:
            prompt += labels
        
        # Get the image path from the row
        image = sample['image']
        if image.mode != "RGB":
            image = image.convert("RGB")
        if self.transform:
            image = self.transform(image)
        #image = self.image_transform_function(image)
        
        # Tokenize the text input
        encodings = self.tokenizer(prompt, truncation=True, padding='max_length', max_length=self.max_length)
        labels = self.tokenizer(labels, truncation=True, padding='max_length', max_length=self.max_length)['input_ids']
        #encodings = self.processor(text=text, images=image, truncation=True, padding='max_length', max_length=self.max_length, return_tensors="pt")        
        # Add the image and price information to the encodings dictionary
        #encodings['pixel_values'] = image
        #encodings['price'] = row['full_price']
        return encodings['input_ids'], encodings['attention_mask'],image, labels
        #return [torch.tensor(encodings['input_ids']),
        #        torch.tensor(encodings['attention_mask']),
        #        pil_to_tensor(image)]
        #return {key: torch.tensor(val) for key, val in encodings.items()}


import re
def token2dict(text: str, result = {}):
    res = re.search(r"<(.*?)>", text)
    if res is not None:
        key = res.group(1)
        text = text.replace(res.group(0), "", 1)
        value = re.split(r"<(.*?)>", text)[0]
        text = text.replace(value, "", 1)
    else:
        return result
    if len(text) > 0:
        result.update(token2dict(text, result = result))
    else:
        pass
    value = value.replace(' ', '')  # Remove spaces in field value
    result.update({key: value})
    return result


def prompt2dict(prompt: str):
    try:
        prompt = prompt.replace(' ', '').splitlines()[-1]
    except:
        return {}
    return token2dict(prompt, {})


def compute_score(score, target, parsed_pred):
    if '# of test samples' not in score: score['# of test samples'] = 0
    score['# of test samples'] += 1
    prediction = prompt2dict(parsed_pred)
    target = prompt2dict(target)
    print(f"Prediction: {dict(sorted(prediction.items()))}")
    print(f"Answer: {dict(sorted(target.items()))}")
    if 'complete' not in score.keys(): score['complete'] = 0
    correct_keys = 0
    for key in target.keys():
        if key not in score: score[key] = 0
        predic_val = prediction[key] if key in prediction.keys() else False
        score[key] += (target[key] == predic_val)
        correct_keys += (target[key] == predic_val)
    if correct_keys/len(target.keys()) == 1: score['complete'] += 1
    return score


def normalize_score(score, numsample):
    for key in score.keys():
        if key != '# of test samples':
            score[key] = '{:.3f} %'.format(100*score[key]/numsample)
    #score['# of test samples'] = numsample
    return score


def evaluate(model, rank, world_size, val_loader, tokenizer, step, max_samples=None):
    model.eval()
    ddp_loss = torch.zeros(3).to(rank)
    score = {}
    with torch.no_grad():
        for batch_idx, (input_ids, attention_mask, pixel_values, labels) in enumerate(val_loader):
            input_ids.to(rank)
            attention_mask.to(rank)
            pixel_values.to(rank)
            labels.to(rank)
            #labels = input_ids.clone().detach()
            outputs = model(
                input_ids=input_ids, 
                attention_mask=attention_mask, 
                pixel_values=pixel_values, 
                labels=labels
            )
            #ddp_loss[0] += F.nll_loss(outputs.logits, labels, reduction='sum').item()
            ddp_loss[0] = outputs.loss
            # Calculate prediction
            predictions = torch.argmax(outputs.logits, dim=-1)
            ddp_loss[1] += predictions.eq(labels.to(rank)).sum().item()
            ddp_loss[2] += len(input_ids)
            decoded_predictions = tokenizer.decode(predictions[0], skip_special_tokens=True)
            printed_prediction = decoded_predictions.strip("\n")
            logger.info(f'Decoded Prediction: {printed_prediction}')
            decoded_labels = tokenizer.decode(labels[0], skip_special_tokens=True)
            score = compute_score(score, decoded_labels, decoded_predictions)
    dist.all_reduce(ddp_loss, op=dist.ReduceOp.SUM)

    if rank == 0:
        test_loss = ddp_loss[0] / ddp_loss[2]
        logger.info('Test set: Average loss: {:.4f}, Accuracy: {}/{} ({:.2f}%)\n'.format(
            test_loss, int(ddp_loss[1]), int(ddp_loss[2]),
            100. * ddp_loss[1] / ddp_loss[2])) 
    
    return normalize_score(score, score['# of test samples'])


def train(args, model, rank, world_size, train_loader, optimizer, epoch, step, sampler=None):
    # Train the model
    # Set the model to training mode
    model.train()
    ddp_loss = torch.zeros(2).to(rank)
    if sampler:
        sampler.set_epoch(epoch)
    
    #memory use:
    memory_use = []
    for gpuidx in range(nvmlDeviceGetCount()):
        mem = torch.cuda.memory_allocated(device=gpuidx)
        memory_use.append(f'{gpuidx} - {mem//1024**2} MB')
    logger.info(f"Train Loop: GPU memory occupied: {', '.join(memory_use)}.")
    
    #for batch in train_loader:
    for batch_idx, (input_ids, attention_mask, pixel_values, _) in enumerate(train_loader):
        step += 1
        input_ids.to(rank)
        attention_mask.to(rank)
        pixel_values.to(rank)
        labels = input_ids.clone().detach()
        
        outputs = model(
            input_ids=input_ids, 
            attention_mask=attention_mask, 
            pixel_values=pixel_values, 
            labels=labels
        )
        #loss = F.nll_loss(outputs.logits, labels, reduction='sum')
        loss = outputs.loss
        loss.backward()

        predictions = torch.argmax(outputs.logits, dim=-1)            

        if (step % args.accumulation_steps) == 0:
            for param in model.parameters():
                if param.grad is not None:
                    param.grad /= args.accumulation_steps
            optimizer.step()
            optimizer.zero_grad()

        ddp_loss[0] += loss.item()
        ddp_loss[1] += len(input_ids)

        logger.info(f"Epoch: {epoch}, Step: {step}, Batch Loss: {loss.item()}")

    dist.all_reduce(ddp_loss, op=dist.ReduceOp.SUM)
    if rank == 0:
        logger.info(f"Epoch: {epoch}, Training Loss: {ddp_loss[0]/ddp_loss[1]}")
    return step
        
        
def fsdp_main(rank, world_size, tokenizer, args):
    setup(rank, world_size)
    
    # load and split dataset
    split_dataset = load_dataset(split_ratio=args.train_test_ratio, seed=args.seed)
    
    # Create split datasets:
    train_dataset = Dataset(split_dataset['train'], tokenizer, max_length=512)
    val_dataset = Dataset(split_dataset['test'], tokenizer, max_length=512)
    #, eval_mode=True)
    
    # Distributed samplers:
    train_sampler = DistributedSampler(train_dataset, rank=rank, num_replicas=world_size, shuffle=True)
    val_sampler = DistributedSampler(val_dataset, rank=rank, num_replicas=world_size)
    
    # Dataloaders kwargs:
    train_kwargs = {'batch_size': args.batch_size, 'sampler': train_sampler}
    val_kwargs = {'batch_size': args.batch_size, 'sampler': val_sampler}
    cuda_kwargs = {'num_workers': args.num_workers,
                    'pin_memory': True,
                    'shuffle': False}
    train_kwargs.update(cuda_kwargs)
    val_kwargs.update(cuda_kwargs)
    
    # Create dataloaders: 
    train_loader = DataLoader(train_dataset, collate_fn=collate_fn, **train_kwargs)
    val_loader = DataLoader(val_dataset, collate_fn=collate_fn, **val_kwargs)

    my_auto_wrap_policy = functools.partial(
        size_based_auto_wrap_policy, min_num_params=10000
    )

    init_start_event = torch.cuda.Event(enable_timing=True)
    init_end_event = torch.cuda.Event(enable_timing=True)
    
    # Load model
    print_gpu_utilization('Before loading model - ')
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        #device_map=device,
        trust_remote_code=True,
        torch_dtype="bfloat16",
        _attn_implementation='eager'
        #_attn_implementation='flash_attention_2'
    )
    model.to(rank)
    print_gpu_utilization('After loading model - ')
    model = FSDP(model, auto_wrap_policy=my_auto_wrap_policy)
    print_gpu_utilization('After FSDP model - ')
    #model.to(rank)
    #print_gpu_utilization('After FSDP model to rank - ')
    
    # Initialize the optimizer
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    #optimizer = optim.Adadelta(model.parameters(), lr=args.lr)

    scheduler = StepLR(optimizer, step_size=1, gamma=args.gamma)
    init_start_event.record()
    step = 0
    for epoch in range(1, args.training_epochs + 1):
        step = train(args, model, rank, world_size, train_loader, optimizer, epoch, step, sampler=train_sampler)
        if epoch % args.eval_epoch == 0:
            val_score = evaluate(model, rank, world_size, val_loader, tokenizer, step)
            val_score['epoch'] = epoch
            val_score = dict(sorted(val_score.items())) # Sort keys for consistency
            logger.info(f'Validation score: {json.dumps(val_score, indent=2)}')
            metric_logger.info(f'Validation score: {json.dumps(val_score, indent=2)}')
        scheduler.step()

    init_end_event.record()

    if rank == 0:
        print(f"CUDA event elapsed time: {init_start_event.elapsed_time(init_end_event) / 1000}sec")
        print(f"{model}")

    if args.save_model:
        # use a barrier to make sure training is done on all ranks
        dist.barrier()
        states = model.state_dict()
        if rank == 0:
            torch.save(states, OUTPUT_PATH_MODEL)

    cleanup()        

def collate_fn(batch):
    input_ids, attention_mask, images, labels = zip(*batch)
    pixel_values = pil_to_tensor(images[0])
    pixel_values = pixel_values[None, :, :, :,] # Add one dim
    return [torch.tensor(input_ids),
            torch.tensor(attention_mask),
            pixel_values,
            torch.tensor(labels)]
    
if __name__ == "__main__":
    
    __spec__ = None
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default="microsoft/Phi-3.5-vision-instruct")
    parser.add_argument("--train_test_ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--training_epochs", type=int, default=15)
    parser.add_argument("--eval_epoch", type=int, default=1)
    parser.add_argument("--accumulation_steps", type=int, default=20)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument('--gamma', type=float, default=0.7, metavar='M',
                        help='Learning rate step gamma (default: 0.7)')
    parser.add_argument('--save_model', type=bool, default=True,
                        help='For Saving the current Model')
    args, _ = parser.parse_known_args()
    logger.info("Received arguments {}".format(args))

    # Initialize processor and tokenizer for the pre-trained model
    processor = AutoProcessor.from_pretrained(args.model_id, trust_remote_code=True, num_crops=16)
    tokenizer = processor.tokenizer
    
    # Switch to deterministic output:
    torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    
    WORLD_SIZE = torch.cuda.device_count()
    mp.spawn(fsdp_main,
        args=(WORLD_SIZE, tokenizer, args),
        nprocs=WORLD_SIZE,
        join=True)