import argparse
import os
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoProcessor
import numpy as np
from torchvision.transforms.functional import resize, to_pil_image
from torchvision.transforms import v2
import re
import logging, sys
import json
import pytorch_lightning as pl

from pytorch_lightning import Trainer
from pytorch_lightning.plugins import DeepSpeedPlugin
from deepspeed.ops.adam import FusedAdam

TASK_TOKEN = '<task>'

INPUT_PATH_DATASET = '/data/training'
OUTPUT_PATH_MODEL = '/ml/model'
OUTPUT_PATH_LOG = '/output/data'


def setup_logger(name, formatter, log_file, level=logging.INFO):
    handler = logging.FileHandler(log_file)        
    handler.setFormatter(formatter)

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.addHandler(handler)

    return logger

# first file logger
formatter = logging.Formatter('LOG : %(asctime)s : %(message)s')
logger = setup_logger(
    'global_log',
    formatter,
    "{}/florence_2_finetune.log".format(OUTPUT_PATH_LOG)
)
logger.addHandler(logging.StreamHandler())

# second file logger
metric_formatter = logging.Formatter('%(message)s')
metric_logger = setup_logger(
    'metric_logger',
    metric_formatter,
    "{}/florence_2_finetune_metric.log".format(OUTPUT_PATH_LOG)
)


#logging.basicConfig(
#    level=logging.INFO,
#    handlers=[
#        logging.FileHandler("{}/florence_2_finetune.log".format(OUTPUT_PATH_LOG)),
#        logging.StreamHandler(sys.stdout)],
#    format='LOG : %(asctime)s : %(message)s')


# GPU Helpers
from pynvml import *

def print_gpu_utilization(message=None):
    nvmlInit()
    memory_use = []
    for gpunum in range(nvmlDeviceGetCount()):
        handle = nvmlDeviceGetHandleByIndex(gpunum)
        info = nvmlDeviceGetMemoryInfo(handle)
        memory_use.append(f'{gpunum} - {info.used//1024**2} MB')
    logger.info(f"{message}GPU memory occupied: {', '.join(memory_use)}.")


def load_dataset(split_ratio: float, seed: int):
    from datasets import load_dataset
    # Load dataset
    dataset = load_dataset("imagefolder", data_dir=INPUT_PATH_DATASET)#, split='train')

    logger.info(f"Train dataset has {len(dataset['train'])} images")
    logger.info(f"Test dataset has {len(dataset['test'])} images")
    logger.info(f"Dataset features are: {dataset['train'].features.keys()}")
    
    #split_dataset = dataset.train_test_split(test_size=split_ratio, seed=seed)
    return dataset
    
class Dataset(Dataset):
    def __init__(
        self, 
        data, 
        tokenizer,
        max_length,
        transform=None
    ): #image_size):
        
        self.data = data
        self.tokenizer = tokenizer
        self.tokenizer.padding_side = 'left'  # Set padding side to left
        self.max_length = max_length
        self.transform = transform
        
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        # Get the row at the given index
        sample = self.data[idx]
        fields_text = sample['text']
        
        # Create the text input for the model
        text = f"<|user|>\n<|image_1|>\nDescribe the fields of interest?<|end|>\n<|assistant|>\n"
        fields_str = [f'{k}: {fields_text[k]}' for k in fields_text.keys()]
        fields_str = ', '.join(fields_str)
        text = f'{text}{fields_str}<|end|>'
        
        # Get the image path from the row
        image = sample['image']
        if image.mode != "RGB":
            image = image.convert("RGB")
        if self.transform:
            image = self.transform(image)
        image = self.image_transform_function(image)
        
        # Tokenize the text input
        encodings = self.tokenizer(text, truncation=True, padding='max_length', max_length=self.max_length)
        
        # Add the image and price information to the encodings dictionary
        encodings['pixel_values'] = image
        #encodings['price'] = row['full_price']
        
        return {key: torch.tensor(val) for key, val in encodings.items()}

    def image_transform_function(self, image):
        # Convert the image to a numpy array
        image = np.array(image)
        return image

    
class Phi35(pl.LightningModule):
    def __init__(self, config, processor, tokenizer, model):
        super().__init__()
        self.config = config
        self.processor = processor
        self.tokenizer = tokenizer
        self.model = model
        self.epoch = None
        
    def configure_optimizers(self):
        return FusedAdam(self.config)
    
    def training_step(self, batch, batch_idx):
        input_ids, attention_mask, pixel_values = batch

        labels = input_ids.clone().detach()

        outputs = self(
            input_ids=input_ids, 
            attention_mask=attention_mask, 
            pixel_values=pixel_values, 
            labels=labels
        )
        loss = outputs.loss
        self.log("validation_loss", loss, on_step=True, on_epoch=True, sync_dist=True)
        return loss

    
    def validation_step(self, batch, batch_idx):

        input_ids, attention_mask, pixel_values = batch
        labels = input_ids.clone().detach()

        outputs = self(
            input_ids=input_ids, 
            attention_mask=attention_mask, 
            pixel_values=pixel_values, 
            labels=labels
        )
        loss = outputs.loss

        # Calculate price error
        predictions = torch.argmax(outputs.logits, dim=-1)
        logger.info(f'Prediction: {self.tokenizer.decode(predictions[0], skip_special_tokens=True)}')

        return loss

    def train_dataloader(self):
        return train_dataloader

    def val_dataloader(self):
        return val_dataloader
    
    
if __name__ == "__main__":
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default="microsoft/Phi-3.5-vision-instruct")
    parser.add_argument("--train_test_ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--training_epoch", type=int, default=20)
    parser.add_argument("--validation_epoch", type=int, default=5)
    parser.add_argument("--learning_rate", type=float, default=3e-5)
    args, _ = parser.parse_known_args()

    logger.info("Received arguments {}".format(args))
    
    model_id = args.model_id
    train_test_ratio = args.train_test_ratio
    seed = args.seed
    batch_size = args.batch_size
    num_workers = args.num_workers
    num_epochs = args.training_epoch
    val_epoch = args.validation_epoch
    eval_interval = 150  # Evaluate every 'eval_interval' steps
    loss_scaling_factor = 1000.0  # Variable to scale the loss by a certain amount
    step = 0
    accumulation_steps = 64  # Accumulate gradients over this many steps
    
    module_config = {
    "max_epochs": args.training_epoch,
    #"val_check_interval":0.2, # how many times we want to validate during an epoch
    "check_val_every_n_epoch": args.validation_epoch,
    "gradient_clip_val":1.0,
    "lr": args.learning_rate,
    }
    
    # Switch to deterministic output:
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    
    # Initialize processor and tokenizer for the pre-trained model
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True, num_crops=16)
    tokenizer = processor.tokenizer
    
    # Load model
    print_gpu_utilization('Before loading model - ')
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map=device,
        trust_remote_code=True,
        torch_dtype="auto",
        _attn_implementation='eager'
        #_attn_implementation='flash_attention_2'
    )
    print_gpu_utilization('After loading model - ')
    
    # load and split dataset
    split_dataset = load_dataset(split_ratio=train_test_ratio, seed=seed)
    
    # Create dataset and dataloader for training set
    train_dataset = Dataset(split_dataset['train'], tokenizer, max_length=512)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    # Create dataset and dataloader for validation set
    val_dataset = Dataset(split_dataset['test'], tokenizer, max_length=512)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # Data augmentation transform
    #transforms = v2.Compose([
        #v2.RandomRotation((-90,90)), # Random rotation between the selected angles
        #v2.RandomPerspective(),
        #v2.RandomAutocontrast(),
        #v2.ColorJitter(brightness=.7, contrast=.1, hue=.3),
    #])
    
    # Ttrain the model
    # Set the model to training mode
    model = Phi35(module_config, processor, tokenizer, model)
    trainer = Trainer(gpus=-1, strategy="deepspeed_stage_3", precision=16)
    trainer.fit(model)

    #trainer.test()
    #trainer.predict()