"""Data pipeline."""
import json
from typing import List, Tuple, TypeVar

import torch
import torch.distributed as dist
from logging_utils import get_logger
import os

from PIL import Image
from train_utils import create_processor

logger = get_logger()
T_co = TypeVar("T_co", covariant=True)


def chunks(l, n):
    """Yield n number of striped chunks from l."""
    for i in range(0, n):
        yield l[i::n]


###### Load medex pretraining data ######
class MedexPretrainingDataset(torch.utils.data.Dataset):

    def __init__(
        self,
        input_paths: str,
        processor_path: str,
        max_sequence_length=256,
        transform=False,
        sort_json_key: bool = True,
        prompt: str = None,
        dtype: str='bfloat16',
    ):
        self.input_paths = input_paths
        self.num_replicas = dist.get_world_size() if dist.is_initialized() else 1
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.transform = transform
        self.sort_json_key = sort_json_key
        self.processor_path = processor_path
        self.max_sequence_length = max_sequence_length
        self.prompt = prompt
        self.dtype = dtype
        self.__get_metadata(self.input_paths)
        self.__get_image_list(self.input_paths)
        self.__get_processor(self.processor_path)

    def __get_metadata(self, paths: str):
        metadata_file = f"{paths}/metadata.json"
        with open(metadata_file, 'r') as meta_file:
            self.metadata = json.load(meta_file)
        if dist.get_rank() == 0:
            logger.debug(f"Read {len(self.metadata)} samples from file")

    def __get_image_list(self, paths: str):
        image_folder = f"{paths}/img"
        self.images = [f for f in os.listdir(image_folder) if f.endswith('.png')]

    def __get_processor(self, path: str):
        self.processor = create_processor(path)

    def __len__(self) -> int:
        return len(self.metadata)

    def __getitem__(self, idx: int) -> Tuple[Image, str]:
        image_path = self.images[idx]
        image = Image.open(f"{self.input_paths}/img/{image_path}")
        labels_dict = self.metadata[image_path.split('/')[-1]]
        if self.transform:
            image = self.transform(image)
        #image = transforms.PILToTensor()(image)
        #image = transforms.ToTensor()(image)  # This option normalize the tensor in the [0,1] range
        if self.sort_json_key:
            keys = sorted(labels_dict.keys())
        else:
            keys = labels_dict.keys()
        fields_str = ''.join([f'<{k}>{labels_dict[k]}' for k in keys])

        prompt = self.processor.tokenizer.additional_special_tokens[0] + self.processor.tokenizer.bos_token + self.prompt
        inputs = self.processor(
            text=[prompt],
            images=[image],
            suffix=[fields_str],
            return_tensors="pt",
            padding='max_length',
            #truncation="only_second",
            max_length=self.max_sequence_length,
            #tokenize_newline_separately=False
            )
        if self.dtype:
            inputs['pixel_values'] = inputs['pixel_values'].to(torch.bfloat16)
        input_ids = inputs["input_ids"]
        token_type_ids = inputs["token_type_ids"]
        attention_mask = inputs["attention_mask"]
        pixel_values = inputs["pixel_values"]
        labels = inputs["labels"]
        return input_ids, token_type_ids, attention_mask, pixel_values, labels
