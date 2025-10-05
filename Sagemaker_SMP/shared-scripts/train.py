"""Train.py."""
import torch.distributed as dist
import torch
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

from arguments import parse_args
import train_lib

def main():
    """Main function to train GPT."""
    args, _ = parse_args()
    train_lib.main(args)


if __name__ == "__main__":
    main()