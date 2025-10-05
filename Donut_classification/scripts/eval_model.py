import torch
from torch import nn


def model_validation(args, model, processor, validation_loader, device, logger):
    criterion = nn.CrossEntropyLoss()
    model = model.eval()
    with torch.inference_mode():
        correct = 0
        n_samples = 0
        n_batches = 0
        loss = 0.0
        for pixel_values, labels, files_name in validation_loader:
            pixel_values = pixel_values.to(device)
            labels = labels.to(device)
            batch_size = pixel_values.shape[0]
            n_samples += batch_size
            n_batches += 1

            output = model(pixel_values)
            full_loss = criterion(output, labels)
            loss += full_loss.item()
            _, predicted = torch.max(output.data, 1)
            correct += (predicted == labels).sum().item()

        val_score = 100 * correct / n_samples
        val_loss = loss / n_batches
        logger.info(f'Validation score: {val_score:.2f}')
        logger.info(f'Validation loss: {val_loss}')
    return val_score, val_loss
