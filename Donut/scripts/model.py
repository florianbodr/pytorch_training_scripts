from transformers import (
    DonutProcessor,
    VisionEncoderDecoderConfig,
    VisionEncoderDecoderModel,
)


def create_model_processor(args):
    config = VisionEncoderDecoderConfig.from_pretrained(args.model_path)
    config.encoder.image_size = [args.image_width, args.image_height]
    # update max_length of the decoder (for generation)
    config.decoder.max_length = args.max_length
    processor = DonutProcessor.from_pretrained(args.model_path)
    model = VisionEncoderDecoderModel.from_pretrained(args.model_path, config=config)
    processor.image_processor.size = [args.image_width, args.image_height]
    return model, processor


def save_model(args, model, processor):
    model.save_pretrained(args.output_path)
    processor.save_pretrained(args.output_path)


def load_model(model_path):
    config = VisionEncoderDecoderConfig.from_pretrained(model_path)
    processor = DonutProcessor.from_pretrained(model_path)
    model = VisionEncoderDecoderModel.from_pretrained(model_path, config=config)
    return model, processor
