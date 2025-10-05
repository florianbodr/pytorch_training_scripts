import json
import os

from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2


def create_dataloader(args, processor, split: str) -> DataLoader:
    dataset = Dataset(
        args.data_path,
        processor,
        split=split,
    )
    shuffle = True if split == 'train' else False
    batch_size = args.batch_size if split == 'train' else args.validation_batch_size
    dataloader = DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=args.num_workers
    )
    return dataloader


class MedexDataset(Dataset):
    """
    PyTorch Dataset for Medex documents.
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
        split: str = "train",
        transform=None,
    ):
        super().__init__()
        self.processor = processor
        self.split = split
        self.transform = transform
        self.class_dict = {'cat1': 0, 'cat2': 1, 'other': 2}
        self.id_dict = {classid: classstr for classstr, classid in self.class_dict.items()}

        self.data_path = f'/{input_path.strip("/")}/{split}'
        self.__get_metadata(self.data_path)
        self.__get_image_list(self.data_path)

    def __get_metadata(self, paths: str):
        metadata_file = f"{paths}/metadata.json"
        with open(metadata_file, 'r') as meta_file:
            self.metadata = json.load(meta_file)

    def __get_image_list(self, paths: str):
        image_folder = f"{paths}/img"
        self.images = [f for f in os.listdir(image_folder) if f.endswith('.png')]

    def add_tokens(self, token: str):
        """
        Add special tokens to tokenizer and resize the token embeddings of the decoder
        """
        newly_added_num = self.processor.tokenizer.add_tokens(token)
        if newly_added_num > 0:
            self.added_tokens.append(token)

    def convert_id_class(self, idx: int):
        out_class = self.id_dict[idx]
        return out_class

    def convert_class_id(self, classv: str):
        out_id = self.class_dict[classv]
        return out_id

    def __len__(self) -> int:
        return len(self.metadata)
        # return 8

    def __getitem__(self, idx: int):
        """
        Load image from image_path of given dataset_path and convert into input_tensor and labels
        Convert gt data into input_ids (tokenized string)
        Returns:
            input_tensor : preprocessed image
            etc
        """
        image_name = self.images[idx]
        image = Image.open(f"{self.data_path}/img/{image_name}")
        image = v2.Grayscale(num_output_channels=3)(image)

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
        labels = self.convert_class_id(self.metadata[image_name])
        outputs = (pixel_values, labels, image_name)
        return outputs
