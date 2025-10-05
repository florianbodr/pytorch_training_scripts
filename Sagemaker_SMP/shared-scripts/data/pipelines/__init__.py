from data.pipelines.data_pipeline import DataPipeline
from data.pipelines.dummy_data_pipeline import DummyDataPipeline
from data.pipelines.medex_data_pipeline import MedexDataPipeline
from data.pipelines.cord_data_pipeline import CORDDataPipeline


def create_data_pipeline(
    args, start_train_path_index, resume_from_sequence_number, val_resume_from_sequence_number, dp_rank, dp_size
):
    if args.use_synthetic_data:
        data_pipeline = DummyDataPipeline(
            vocabulary_size=args.vocab_size,
            train_batch_size=args.train_batch_size,
            sequence_length=args.max_context_width,
        )
    elif args.dataset_type == "medex":
        data_pipeline = MedexDataPipeline(
            dataset_train_path=args.training_dir,
            processor_path=args.hf_pretrained_model_name_or_dir,
            train_batch_size=args.train_batch_size,
            prompt=args.prompt,
            val_split_ratio=args.val_split_ratio if args.validation_freq else None,
            val_batch_size=args.val_batch_size if args.validation_freq else None,
            seed=args.seed,
            num_workers=args.data_num_workers,
            resume_from_sequence_number=resume_from_sequence_number,
            val_resume_from_sequence_number=val_resume_from_sequence_number,
            dp_rank=dp_rank,
            dp_size=dp_size,
        )
    elif args.dataset_type == "CORD":
        data_pipeline = CORDDataPipeline(
            dataset_train_path=args.training_dir,
            processor_path=args.hf_pretrained_model_name_or_dir,
            train_batch_size=args.train_batch_size,
            prompt=args.prompt,
            val_batch_size=args.val_batch_size if args.validation_freq else None,
            seed=args.seed,
            num_workers=args.data_num_workers,
            resume_from_sequence_number=resume_from_sequence_number,
            val_resume_from_sequence_number=val_resume_from_sequence_number,
            dp_rank=dp_rank,
            dp_size=dp_size,
        )
    return data_pipeline