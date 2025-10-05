"""Data pipeline."""
import json
from typing import List, Tuple, TypeVar

import torch
import torch.distributed as dist
from logging_utils import get_logger

from PIL import Image
from train_utils import create_processor

from datasets import load_dataset, Features

logger = get_logger()
T_co = TypeVar("T_co", covariant=True)


def chunks(l, n):
    """Yield n number of striped chunks from l."""
    for i in range(0, n):
        yield l[i::n]


###### Load medex pretraining data ######
class CORDDataset(torch.utils.data.Dataset):

    def __init__(
        self,
        input_paths: str,
        processor_path: str,
        max_sequence_length=256,
        validation=False,
        transform=False,
        sort_json_key: bool = True,
        prompt: str = None,
        dtype: str = 'bfloat16',
    ):
        self.input_paths = input_paths
        self.num_replicas = dist.get_world_size() if dist.is_initialized() else 1
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.transform = transform
        self.validation = validation
        self.sort_json_key = sort_json_key
        self.processor_path = processor_path
        self.max_sequence_length = max_sequence_length
        self.prompt = prompt
        self.dtype = dtype
        self.__get_dataset(self.input_paths)
        self.__get_processor(self.processor_path)

    def __get_dataset(self, paths: str):
        data_files = {
            "test": "test-00000-of-00001-9c204eb3f4e11791.parquet",
            "train": [
                "train-00000-of-00004-b4aaeceff1d90ecb.parquet",
                "train-00001-of-00004-7dbbe248962764c5.parquet",
                "train-00002-of-00004-688fe1305a55e5cc.parquet",
                "train-00003-of-00004-2d0cd200555ed7fd.parquet"
            ],
        }
        feats = Features.from_dict({
            "image": {"decode": True, "id": None, "_type": "Image"},
            "ground_truth": {"dtype": "string", "id": None, "_type": "Value"}
            }
                                  )
        datasets = load_dataset(
            "parquet",
            data_dir=paths,
            data_files=data_files,
            features=feats)
        if self.validation:
            self.dataset = datasets['test'].select(range(32))
            if dist.get_rank() == 0:
                logger.info(f"Read {len(self.dataset)} test samples from file")
        else:
            self.dataset = datasets['train'].select(range(16))
            if dist.get_rank() == 0:
                logger.info(f"Read {len(self.dataset)} train samples from file")

    def __get_processor(self, path: str):
        self.processor = create_processor(path)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> Tuple[Image, str]:
        image = self.dataset[idx]['image']
        labels_dict = json.loads(self.dataset[idx]['ground_truth'])['gt_parse']
        if self.transform:
            image = self.transform(image)
        #image = transforms.PILToTensor()(image)
        #image = transforms.ToTensor()(image)  # This option normalize the tensor in the [0,1] range
        fields_str = self.dict2tokens(labels_dict)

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
        if self.dtype == 'bfloat16':
            inputs['pixel_values'] = inputs['pixel_values'].to(torch.bfloat16)
        elif self.dtype == 'float32':
            inputs['pixel_values'] = inputs['pixel_values'].to(torch.float32)
        else:
            inputs['pixel_values'] = inputs['pixel_values']
        input_ids = inputs["input_ids"]
        token_type_ids = inputs["token_type_ids"]
        attention_mask = inputs["attention_mask"]
        pixel_values = inputs["pixel_values"]
        labels = inputs["labels"]
        return input_ids, token_type_ids, attention_mask, pixel_values, labels

    def dict2tokens(self, labels: dict) -> str:
        out_string = ''
        if 'menu' in labels.keys():
            if isinstance(labels['menu'], list):
                item = labels['menu'][0]
            else:
                item = labels['menu']
            if 'nm' in item.keys() and 'price' in item.keys():
                out_string += ''.join([f'<{k}>{item[k]}' for k in ['nm', 'price']])
            else:
                out_string += ''.join([f'<{k}>null' for k in ['nm', 'price']])
        else:
            out_string += ''.join([f'<{k}>null' for k in ['nm', 'price']])
        if 'total' in labels.keys():
            if isinstance(labels['total'], list):
                item = labels['total'][0]
            else:
                item = labels['total']
            if 'total_price' in item.keys():
                k = 'total_price'
                out_string += f'<{k}>{item[k]}'
            else:
                out_string += f'<total_price>null'
        else:
            out_string += f'<total_price>null'
        return out_string