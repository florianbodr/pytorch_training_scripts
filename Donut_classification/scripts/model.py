import os

import torch
from torch import nn
from transformers import (
    DonutProcessor,
    DonutSwinModel,
    DonutSwinPreTrainedModel,
    VisionEncoderDecoderConfig,
    VisionEncoderDecoderModel,
)


class DonutForImageClassification(DonutSwinPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.swin = DonutSwinModel(config)
        self.dropout = nn.Dropout(0.5)
        self.classifier = nn.Linear(self.swin.num_features, config.num_labels)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        outputs = self.swin(pixel_values)
        pooled_output = outputs[1]
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        return logits


def create_model_processor(args):
    config = VisionEncoderDecoderConfig.from_pretrained(args.model_path)
    config.encoder.image_size = [args.image_width, args.image_height]
    # update max_length of the decoder (for generation)
    processor = DonutProcessor.from_pretrained(args.model_path)
    model = VisionEncoderDecoderModel.from_pretrained(args.model_path, config=config)
    processor.image_processor.size = [args.image_width, args.image_height]
    encoder_path = os.path.join(args.model_path, "donut_encoder")
    model.encoder.save_pretrained(encoder_path)
    model = DonutForImageClassification.from_pretrained(encoder_path, num_labels=args.num_labels)
    return model, processor


def save_model(args, model, processor):
    model.save_pretrained(args.output_path)
    processor.save_pretrained(args.output_path)


def load_model(args):
    processor = DonutProcessor.from_pretrained(args.output_path)
    model = DonutForImageClassification.from_pretrained(
        args.output_path, num_labels=args.num_labels
    )
    return model, processor
