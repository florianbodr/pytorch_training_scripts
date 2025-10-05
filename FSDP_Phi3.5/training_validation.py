import argparse
import os
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoProcessor
import torch.optim as optim
import numpy as np
from torchvision.transforms.functional import resize, to_pil_image
from torchvision.transforms import v2
import re
import logging, sys
import json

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

def evaluate(model, val_loader, device, tokenizer, step, log_indices, max_samples=None):
    model.eval()
    total_loss = 0
    log_images = []
    log_gt_texts = []
    log_pred_texts = []

    with torch.no_grad():
        for i, batch in enumerate(val_loader):
            if max_samples and i >= max_samples:
                break

            if batch is None:  # Skip if the batch is None
                continue

            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            pixel_values = batch['pixel_values'].to(device)
            labels = input_ids.clone().detach()

            outputs = model(
                input_ids=input_ids, 
                attention_mask=attention_mask, 
                pixel_values=pixel_values, 
                labels=labels
            )
            loss = outputs.loss
            total_loss += loss.item()

            # Calculate price error
            predictions = torch.argmax(outputs.logits, dim=-1)
            logger.info(f'Prediction: {tokenizer.decode(predictions[0], skip_special_tokens=True)}')

            # Log images, ground truth texts, and predicted texts
            if i in log_indices:
                log_images.append(pixel_values.cpu().squeeze().numpy())
                log_gt_texts.append(tokenizer.decode(labels[0], skip_special_tokens=True))
                log_pred_texts.append(tokenizer.decode(predictions[0], skip_special_tokens=True))

                # Convert image to PIL format
                pil_img = to_pil_image(resize(torch.from_numpy(log_images[-1]).permute(2, 0, 1), (336, 336))).convert("RGB")
            # A TEST to fit on G5
            torch.cuda.empty_cache()    
    avg_loss = total_loss / (i + 1)  # i+1 to account for the loop index
    model.train()

    return avg_loss


if __name__ == "__main__":
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default="microsoft/Phi-3.5-vision-instruct")
    parser.add_argument("--train_test_ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--training_epoch", type=int, default=20)
    parser.add_argument("--validation_epoch", type=int, default=5)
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
    model.to(device)
    print_gpu_utilization('After loading model - ')
    
    # Initialize the optimizer
    optimizer = optim.AdamW(model.parameters(), lr=5e-5)
    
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
    model.train()

    # Training loop for the specified number of epochs
    for epoch in range(num_epochs):
        total_train_loss = 0
        batch_count = 0

        for batch in train_loader:
            step += 1

            if batch is None:  # Skip if the batch is None
                continue

            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            pixel_values = batch['pixel_values'].to(device)
            labels = input_ids.clone().detach()

            outputs = model(
                input_ids=input_ids, 
                attention_mask=attention_mask, 
                pixel_values=pixel_values, 
                labels=labels
            )
            loss = outputs.loss
            total_loss = loss
            predictions = torch.argmax(outputs.logits, dim=-1)            

            total_loss.backward()

            if (step % accumulation_steps) == 0:
                for param in model.parameters():
                    if param.grad is not None:
                        param.grad /= accumulation_steps
                optimizer.step()
                optimizer.zero_grad()

            total_train_loss += total_loss.item()
            batch_count += 1

            logger.info(f"Epoch: {epoch}, Step: {step}, Batch Loss: {total_loss.item()}")

            if step % eval_interval == 0:
                val_loss = evaluate(model, val_loader, device, tokenizer=tokenizer, log_indices=log_indices, step=step )
                logger.info(f"Step: {step}, Validation Loss: {val_loss}, Step: {step}")

                # Save the best model based on validation loss
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    model.save_pretrained(OUTPUT_PATH_MODEL, safe_serialization=False)
                    tokenizer.save_pretrained(OUTPUT_PATH_MODEL)

                avg_train_loss = total_train_loss / batch_count

        logger.info(f"Epoch: {epoch}, Average Training Loss: {avg_train_loss}")
