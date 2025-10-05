import argparse


def parse_args():
    parser = argparse.ArgumentParser()
    # PATH
    parser.add_argument('--data_path', type=str, default='/data/data')
    parser.add_argument('--model_path', type=str, default='/data/model')
    parser.add_argument('--output_path', type=str, default='/ml/model')
    # DATA
    parser.add_argument('--task_token', type=str, default='<tasktoken>')
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--validation_batch_size', type=int, default=1)
    parser.add_argument('--num_workers', type=int, default=1)
    # MODEL
    parser.add_argument('--model_name', type=str, default='Florence2')
    parser.add_argument(
        '--dtype', type=str, default='bfloat16', choices=['float32', 'bfloat16', 'float16']
    )
    parser.add_argument('--freeze_image_encoder', type=int, default=0)
    parser.add_argument('--max_length', type=int, default=512)
    parser.add_argument('--epoch', type=int, default=1)
    parser.add_argument('--validation_epoch', type=int, default=1)
    parser.add_argument('--learning_rate', type=float, default=3e-5)
    parser.add_argument('--start_lr_factor', type=float, default=1 / 3)
    parser.add_argument('--accumulation_steps', type=int, default=1)
    parser.add_argument('--clip', type=int, default=1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument(
        '--patience', type=int, default=5, help='Number of epoch of patience in early stopper'
    )
    parser.add_argument(
        '--min_delta',
        type=float,
        default=0.0,
        help='Minimum delta for a change in loss to be considered improvement',
    )

    args, _ = parser.parse_known_args()
    return args
