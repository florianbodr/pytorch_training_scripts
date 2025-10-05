"""Data pipeline."""
from typing import List, Union

from data.dataset.CORD_dataset import CORDDataset
from data.pipelines.data_pipeline import DataPipeline
from logging_utils import get_logger


logger = get_logger()


class CORDDataPipeline(DataPipeline):
    def __init__(
        self,
        dataset_train_path,
        processor_path,
        train_batch_size,
        prompt: str,
        val_split_ratio=0,
        val_batch_size=None,
        start_path_index=0,
        use_last_file_only_for_valid=False,
        sequence_length=256,
        dataset_type="CORD",
        seed=42,
        num_workers=0,
        resume_from_sequence_number=0,
        val_resume_from_sequence_number=0,
        dp_rank=0,
        dp_size=1,
        shuffle=False
    ):
        super().__init__(
            train_batch_size,
            val_batch_size=val_batch_size,
            seed=seed,
            num_workers=num_workers,
            resume_from_sequence_number=resume_from_sequence_number,
            val_resume_from_sequence_number=val_resume_from_sequence_number,
            dp_rank=dp_rank,
            dp_size=dp_size,
            shuffle=shuffle,
        )
        self.sequence_length = sequence_length
        self.train_paths = dataset_train_path
        self.start_path_index = start_path_index
        self.processor_path = processor_path
        self.prompt = prompt
        self.val_split_ratio = val_split_ratio
        # needs to be called explicitly
        self.create_train_dataset()

    def create_train_dataset(self):
        self.train_dataset = CORDDataset(
            self.train_paths,
            max_sequence_length=self.sequence_length,
            processor_path=self.processor_path,
            prompt=self.prompt,
            validation=False
        )
        self.val_dataset = CORDDataset(
            self.train_paths,
            max_sequence_length=self.sequence_length,
            processor_path=self.processor_path,
            prompt=self.prompt,
            validation=True
        )
        self.val_dataloader = self._create_dataloader(self.val_dataset, self.val_batch_size, self.val_resume_from_sequence_number)
        self.train_dataloader = self._create_dataloader(self.train_dataset, self.train_batch_size, self.resume_from_sequence_number)

    def get_batch(self, data):
        input_ids, token_type_ids, attention_mask, pixel_values, labels = data
        return input_ids, token_type_ids, attention_mask, pixel_values, labels

    def get_val_batch(self, data):
        input_ids, token_type_ids, attention_mask, pixel_values, labels = data
        return input_ids, token_type_ids, attention_mask, pixel_values, labels
