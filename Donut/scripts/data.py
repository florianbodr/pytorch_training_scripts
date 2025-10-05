import json
import os

from PIL import Image
from torch.utils.data import DataLoader, Dataset


def create_dataloader(args, processor, split: str) -> DataLoader:
    dataset = Dataset(
        args.data_path,
        processor,
        max_length=args.max_length,
        split=split,
        sort_json_key=False,  # transform=transforms
    )
    shuffle = True if split == 'train' else False
    batch_size = args.batch_size if split == 'train' else args.validation_batch_size
    dataloader = DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=args.num_workers
    )
    return dataloader


class Dataset(Dataset):
    """
    PyTorch Dataset for image documents.
    The following folder structure must be respected:
    args.data_path/
    ├── train/
    │   ├── metadata.json
    │   └── img
    │       |── foo.png
    │       |── bar.png
    |       └── ...
    └── validation/
        ├── metadata.json
        └── img
            |── 3.png
            |── xy.png
            └── ...
    The metadata.json contains all the labels for the files in the img folder.
    It follows the structure: {"image1_file_name":{"key1": "value", "key2": "value", ...}}
    Args:
        dataset_name_or_path: name of dataset (available at huggingface.co/datasets) or the path containing image files and metadata.jsonl
        max_length: the max number of tokens for the target sequences
        split: whether to load "train", "validation" or "test" split
        ignore_id: ignore_index for torch.nn.CrossEntropyLoss
        task_start_token: the special token to be fed to the decoder to conduct the target task
        prompt_end_token: the special token at the end of the sequences
        sort_json_key: whether or not to sort the JSON keys
    """

    def __init__(
        self,
        input_path: str,
        processor,
        max_length: int,
        split: str = "train",
        ignore_id: int = -100,
        task_start_token: str = "",
        prompt_end_token: str = "",
        sort_json_key: bool = True,
        transform=None,
    ):
        super().__init__()

        self.max_length = max_length
        self.processor = processor
        self.split = split
        self.ignore_id = ignore_id
        self.task_start_token = task_start_token
        self.prompt_end_token = prompt_end_token if prompt_end_token else task_start_token
        self.sort_json_key = sort_json_key
        self.transform = transform
        self.added_tokens = []

        self.data_path = f'/{input_path.strip("/")}/{split}'
        self.__get_metadata(self.data_path)
        self.__get_image_list(self.data_path)

        self.add_tokens([self.task_start_token, self.prompt_end_token])
        self.prompt_end_token_id = processor.tokenizer.convert_tokens_to_ids(self.prompt_end_token)

    def __get_metadata(self, paths: str):
        metadata_file = f"{paths}/metadata.json"
        with open(metadata_file, 'r') as meta_file:
            self.metadata = json.load(meta_file)
        for key in self.metadata.keys():
            self.metadata[key]['gt_tokenized'] = self._parse_sample_labels(self.metadata[key])
        print(f"Read {len(self.metadata)} {self.split} files labels from metadata.json")

    def __get_image_list(self, paths: str):
        image_folder = f"{paths}/img"
        self.images = [f for f in os.listdir(image_folder) if f.endswith('.png')]

    def _parse_sample_labels(self, sample):
        tokenized_label = (
            self.json2token(
                sample,
                update_special_tokens_for_json_key=self.split == "train",
                sort_json_key=self.sort_json_key,
            )
            + self.processor.tokenizer.eos_token
        )
        return tokenized_label

    def json2token(
        self, obj, update_special_tokens_for_json_key: bool = True, sort_json_key: bool = True
    ):
        """
        Convert an ordered JSON object into a token sequence
        """
        if type(obj) == dict:
            output = ""
            if sort_json_key:
                keys = sorted(obj.keys(), reverse=True)
            else:
                keys = obj.keys()
            for k in keys:
                if update_special_tokens_for_json_key:
                    self.add_tokens(fr"<s_{k}>") if fr"<s_{k}>" not in self.added_tokens else None
                    (
                        self.add_tokens(fr"</s_{k}>")
                        if fr"</s_{k}>" not in self.added_tokens
                        else None
                    )
                output += (
                    fr"<s_{k}>"
                    + self.json2token(obj[k], update_special_tokens_for_json_key, sort_json_key)
                    + fr"</s_{k}>"
                )
            return output
        else:
            obj = str(obj)
            if f"<{obj}/>" in self.added_tokens:
                obj = f"<{obj}/>"  # for categorical special tokens
            return obj

    def add_tokens(self, token: str):
        """
        Add special tokens to tokenizer and resize the token embeddings of the decoder
        """
        newly_added_num = self.processor.tokenizer.add_tokens(token)
        if newly_added_num > 0:
            self.added_tokens.append(token)

    def __len__(self) -> int:
        return len(self.metadata)
        # return 8

    def __getitem__(self, idx: int):
        """
        Load image from image_path of given dataset_path and convert into input_tensor and labels
        Convert gt data into input_ids (tokenized string)
        Returns:
            input_tensor : preprocessed image
            input_ids : tokenized gt_data
            labels : masked labels (model doesn't need to predict prompt and pad token)
        """
        image_name = self.images[idx]
        image = Image.open(f"{self.data_path}/img/{image_name}")

        # inputs
        pixel_values = self.processor(
            images=image,
            # random_padding=self.split == "train",  # deprecataed
            return_tensors="pt",
            # legacy=False,
        ).pixel_values
        pixel_values = pixel_values.squeeze()

        # image augmentation
        if self.transform:
            pixel_values = self.transform(pixel_values)

        # targets
        # input_ids = self.processor.tokenizer(
        input_ids = self.processor(
            images=None,
            text=self.metadata[image_name]['gt_tokenized'],
            add_special_tokens=False,  # Will default to false
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
            # legacy=False,
        )["input_ids"].squeeze(0)

        labels = input_ids.clone()
        labels[labels == self.processor.tokenizer.pad_token_id] = (
            self.ignore_id
        )  # model doesn't need to predict pad token
        if self.split in ['validation', 'test']:  # We also return the file name in validation
            outputs = (pixel_values, labels, image_name)
        else:
            outputs = (pixel_values, labels)
        return outputs
