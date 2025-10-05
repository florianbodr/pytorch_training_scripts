import logging
import os

import numpy as np
import pandas as pd
import torch
from arguments import parse_args
from data import create_dataloader
from eval_model import generate_predictions
from model import create_model_processor, reload_model_processor
from train_helpers import train_model


def setup_logger(name, formatter, log_file, level=logging.INFO):
    handler = logging.FileHandler(log_file)
    handler.setFormatter(formatter)

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.addHandler(handler)

    return logger


def main(args):
    
    # Switch to deterministic output:
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True

    # move model to GPU if it's available
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model, processor = create_model_processor(args)
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    train_loader = create_dataloader(args, processor, split='train')
    validation_loader = create_dataloader(args, processor, split='validation')
    test_loader = create_dataloader(args, processor, split='test')

    model.resize_token_embeddings(len(processor.tokenizer))
    iters = args.epoch * (len(train_loader) // args.batch_size)
    scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=args.start_lr_factor, total_iters=iters
    )

    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.decoder_start_token_id = processor.tokenizer.convert_tokens_to_ids(
        [args.task_token]
    )[0]

    model = train_model(
        args,
        model,
        optimizer,
        processor,
        scheduler,
        train_loader,
        validation_loader,
        test_loader,
        device,
        logger,
        prediction_logger,
    )
    model, processor = reload_model_processor(args)
    model = model.to(device)
    test_score, test_loss, test_predictions = generate_predictions(
        args, model, processor, test_loader, device
    )
    with open(os.path.join(args.output_path, 'final_test_predictions.jsonl'), 'w') as outfile:
        outfile.write('\n'.join(pred for pred in test_predictions))


if __name__ == "__main__":
    args = parse_args()

    # first file logger
    formatter = logging.Formatter('LOG : %(asctime)s : %(message)s')
    logger = setup_logger(
        'global_log', formatter, "{}/florence_2_finetune.log".format(args.output_path)
    )
    logger.addHandler(logging.StreamHandler())

    # second file logger
    prediction_formatter = logging.Formatter('%(message)s')
    prediction_logger = setup_logger(
        'metric_logger',
        prediction_formatter,
        "{}/florence_2_finetune_predictions.log".format(args.output_path),
    )
    prediction_logger.addHandler(logging.StreamHandler())
    main(args)
