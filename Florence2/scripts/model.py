import os

import torch
from accelerate import init_empty_weights
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoProcessor,
)


def get_dtype(args):
    if args.dtype == 'float32':
        return torch.float32
    if args.dtype == 'bfloat16':
        return torch.bfloat16
    if args.dtype == 'float16':
        return torch.float16
    return torch.float32


def create_model_processor(args):
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=get_dtype(args), trust_remote_code=True
    )
    if bool(args.freeze_image_encoder):
        for param in model.vision_tower.parameters():
            param.is_trainable = False
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    return model, processor


def save_model(args, model, processor):
    torch.save(model.state_dict(), os.path.join(args.output_path, 'state_dict.pth'))
    processor.save_pretrained(args.output_path)


def reload_model_processor(args):
    config = AutoConfig.from_pretrained(args.model_path, trust_remote_code=True)
    processor = AutoProcessor.from_pretrained(args.output_path, trust_remote_code=True)
    config.vocab_size = len(processor.tokenizer)
    config.text_config.vocab_size = len(processor.tokenizer)
    config.pad_token_id = processor.tokenizer.pad_token_id
    config.decoder_start_token_id = processor.tokenizer.convert_tokens_to_ids([args.task_token])[0]

    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(
            config, trust_remote_code=True, torch_dtype=get_dtype(args)
        )
    model.load_state_dict(
        torch.load(os.path.join(args.output_path, 'state_dict.pth'), weights_only=True),
        assign=True,
    )
    return model, processor
