"""Train utils."""

import functools

import numpy as np
import torch

# pylint: disable=import-error,import-outside-toplevel,invalid-name,no-member,no-name-in-module,protected-access
import transformers
from fsdp_utils import get_transformer_layer
from learning_rates import AnnealingLR  # pylint: disable=wrong-import-order
from logging_utils import get_logger
from packaging import version as pversion
from torch.nn import LayerNorm

from transformers.models.llama.modeling_llama import LlamaRMSNorm

_logger = get_logger()

def compute_num_params(model):
    """Get num params."""
    num_params = 0
    seen = set()
    for p in model.parameters():  # pylint: disable=invalid-name
        if p not in seen:
            seen.add(p)
            if hasattr(p, "ds_shape"):
                num_params += np.prod(p.ds_shape)
            else:
                num_params += np.prod(p.size())

    return num_params


def compute_tflops(args, global_batch_size, step_time, world_size):
    # Based on
    # https://github.com/NVIDIA/Megatron-LM/blob/ba773259dbe5735fbd91ca41e7f4ded60b335c52/megatron/training/training.py#L65
    # Attention projection size.
    kv_channels = args.hidden_width // args.num_heads
    query_projection_size = kv_channels * args.num_heads
    query_projection_to_hidden_size_ratio = query_projection_size / args.hidden_width

    # Group Query Attention.
    if not args.num_key_value_heads:
        args.num_key_value_heads = args.num_heads

    # MoE.
    num_experts_routed_to = 1 if args.moe == 0 else args.num_experts_per_tok
    gated_linear_multiplier = 3/2 if args.moe > 0 else 1

    # Compute the number of floating point operations
    num_flops = (
        12
        * global_batch_size
        * args.max_context_width
        * args.num_layers
        * args.hidden_width
        * args.hidden_width
        * (
            # Attention.
            (
                (
                    1
                    + (args.num_key_value_heads / args.num_heads)
                    + (args.max_context_width / args.hidden_width)
                ) * query_projection_to_hidden_size_ratio
            )
            # MLP.
            + (
                (args.intermediate_size / args.hidden_width)
                * num_experts_routed_to
                * gated_linear_multiplier
            )
            # Logit.
            + (args.vocab_size / (2 * args.num_layers * args.hidden_width))
        )
    )

    # Convert to TFLOPs per GPU
    tflops_per_gpu = num_flops / (
                 step_time * 10**12 * world_size)
    return tflops_per_gpu


def get_learning_rate_scheduler(optimizer, args):
    """Get learning rate scheduler."""
    use_checkpoint_lr_scheduler = args.resume_from_checkpoint is not None

    # Add linear learning rate scheduler.
    if args.lr_decay_iters is not None:
        num_iters = args.lr_decay_iters
    else:
        num_iters = args.max_steps
    num_iters = max(1, num_iters)
    init_step = 0
    warmup_iter = args.warmup * num_iters
    plateau_iter = warmup_iter + args.plateau * num_iters
    lr_scheduler = AnnealingLR(
        optimizer,
        start_lr=args.lr,
        warmup_iter=warmup_iter,
        plateau_iter=plateau_iter,
        total_iters=num_iters,
        decay_style=args.lr_decay_style,
        last_iter=init_step,
        min_lr=args.min_lr,
        use_checkpoint_lr_scheduler=use_checkpoint_lr_scheduler,
        override_lr_scheduler=False,
    )

    return lr_scheduler


def get_param_groups_by_weight_decay(module):
    """Get param groups."""
    weight_decay_params = {"params": []}
    no_weight_decay_params = {"params": [], "weight_decay": 0.0}
    param_ids = set()

    for module_ in module.modules():
        # if isinstance(module_, FusedLayerNorm) or
        if isinstance(module_, (LayerNorm, LlamaRMSNorm)):
            for p in list(
                module_._parameters.values()
            ):  # pylint: disable=invalid-name,protected-access
                if p is not None and id(p) not in param_ids:
                    no_weight_decay_params["params"].append(p)
                    param_ids.add(id(p))
        else:
            for n, p in list(
                module_._parameters.items()
            ):  # pylint: disable=invalid-name,protected-access
                if p is not None and n != "bias" and id(p) not in param_ids:
                    weight_decay_params["params"].append(p)
                    param_ids.add(id(p))
            for n, p in list(
                module_._parameters.items()
            ):  # pylint: disable=invalid-name,protected-access
                if p is not None and n == "bias" and id(p) not in param_ids:
                    no_weight_decay_params["params"].append(p)
                    param_ids.add(id(p))
    return weight_decay_params, no_weight_decay_params


def create_model(args, model_config, pretrained_model_weights=None):
    """Create model."""

    if pretrained_model_weights:
        _logger.info("Loading pretrained weights from %s.", pretrained_model_weights)
        if pversion.parse(transformers.__version__) < pversion.parse("4.37.1"):
            _logger.info("Please use a newer transformer version!")
        else:
            if args.model_type.startswith('paligemma'):
                from transformers import PaliGemmaForConditionalGeneration
                model = PaliGemmaForConditionalGeneration.from_pretrained(
                    pretrained_model_weights,
                    attn_implementation="flash_attention_2",
                    #torch_dtype=torch.bfloat16,
                    #revision="bfloat16",
                    local_files_only=True,
                )
                for param in model.vision_tower.parameters():
                    param.requires_grad = False
                for param in model.multi_modal_projector.parameters():
                    param.requires_grad = False
            else:
                from transformers import AutoModelForCausalLM
                model = AutoModelForCausalLM.from_pretrained(
                     pretrained_model_weights,
                     attn_implementation="flash_attention_2",
                     config=model_config
                 )
    else:
        if pversion.parse(transformers.__version__) < pversion.parse("4.37.1"):
            model = AutoModelForCausalLM.from_config(model_config)
        else:
            model = AutoModelForCausalLM.from_config(model_config, attn_implementation="flash_attention_2")

    return model


def create_processor(path):
    return transformers.AutoProcessor.from_pretrained(path)


def apply_activation_checkpoint(args, model=None):
    """Apply activation checkpoint."""
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        CheckpointImpl,
        apply_activation_checkpointing,
        checkpoint_wrapper,
    )

    transformer_layer = get_transformer_layer(args.model_type, args.use_smp_implementation)
    check_fn_gpt = lambda submodule: isinstance(  # pylint: disable=unnecessary-lambda-assignment
        submodule, transformer_layer
    )

    if args.fp8==1 and args.use_smp_implementation==1:
        import transformer_engine
        import torch.sagemaker as tsm
        checkpoint_fn = functools.partial(
            transformer_engine.pytorch.checkpoint,
            distribute_saved_activations=False,
            get_cuda_rng_tracker=tsm.state.get_rng_state_tracker,
            tp_group=tsm.state.tp_process_group,
        )
        checkpoint_impl = CheckpointImpl.NO_REENTRANT
    else:
        checkpoint_fn = None
        checkpoint_impl=CheckpointImpl.REENTRANT

    # flash attn v2 does not work with no_reentrant
    # our activation offloading for 2.0 also does not work with no_reentrant
    entrant_wrapper = functools.partial(
        checkpoint_wrapper, checkpoint_impl=checkpoint_impl, checkpoint_fn=checkpoint_fn
    )
    apply_activation_checkpointing(
        model, checkpoint_wrapper_fn=entrant_wrapper, check_fn=check_fn_gpt
    )
