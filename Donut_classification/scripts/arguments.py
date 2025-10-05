import argparse


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment', type=str, default='fields-extraction')
    # PATH
    parser.add_argument('--data_path', type=str, default='/data/data')
    parser.add_argument('--model_path', type=str, default='/data/model')
    parser.add_argument('--output_path', type=str, default='/ml/model')
    # DATA
    parser.add_argument('--image_width', type=int, default=720)
    parser.add_argument('--image_height', type=int, default=960)
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--validation_batch_size', type=int, default=1)
    parser.add_argument('--num_workers', type=int, default=1)
    parser.add_argument('--num_labels', type=int, default=3)
    # MODEL
    parser.add_argument('--model_name', type=str, default='donut_base')
    parser.add_argument('--max_length', type=int, default=512)
    parser.add_argument('--epoch', type=int, default=1)
    parser.add_argument('--validation_epoch', type=int, default=1)
    parser.add_argument('--learning_rate', type=float, default=3e-5)
    parser.add_argument('--accumulation_steps', type=int, default=1)
    parser.add_argument('--clip', type=float, default=1)
    parser.add_argument(
        '--patience', type=int, default=5, help='Number of epoch of patience in early stopper'
    )
    parser.add_argument(
        '--min_delta',
        type=float,
        default=0.0,
        help='Minimum delta for a change in loss to be considered improvement',
    )
    parser.add_argument('--seed', type=int, default=42)

    args, _ = parser.parse_known_args()
    return args
