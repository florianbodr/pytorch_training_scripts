import os

import mlflow
import torch
from eval_model import model_validation
from model import save_model
from torch import nn


class EarlyStopper:
    def __init__(self, patience=5, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.best_score = None
        self.counter = 0
        self.save_model = False
        self.min_validation_loss = float('inf')

    def early_stop(self, validation_loss, validation_score):
        if validation_score - self.min_delta > self.best_score:
            self.min_validation_loss = validation_loss
            self.best_score = validation_score
            self.counter = 0
            self.save_model = True
        else:
            self.counter += 1
            self.save_model = False
            if self.counter >= self.patience:
                return True
        return False


def save_predictions(args, predictions, pred_name):
    with open(os.path.join(args.output_path, pred_name), 'w') as outfile:
        outfile.write('\n'.join(pred for pred in predictions))


def train_model(
    args,
    model,
    optimizer,
    processor,
    train_loader,
    validation_loader,
    device,
    logger,
    prediction_logger,
):
    step = 0
    early_stopper = EarlyStopper(patience=args.patience, min_delta=args.min_delta)
    criterion = nn.CrossEntropyLoss()
    for epoch in range(1, args.epoch + 1):
        logger.info(f'Training @ Epoch: {epoch}')
        optimizer.zero_grad()
        training_loss = 0
        model = model.train()
        for pixel_values, labels, fnames in train_loader:
            step += 1
            pixel_values = pixel_values.to(device)
            labels = labels.to(device)
            outputs = model(pixel_values=pixel_values)
            loss = criterion(outputs, labels)
            loss.backward()
            training_loss += loss.item()
            # print(f'step: {step} - Training loss: {loss.item()}')
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            if (step % args.accumulation_steps) == 0:
                for param in model.parameters():
                    if param.grad is not None:
                        param.grad /= args.accumulation_steps
                optimizer.step()
                optimizer.zero_grad()
        epoch_loss = training_loss / len(train_loader)
        logger.info(f'Epoch: {epoch} - training loss: {epoch_loss}')
        if (epoch) % args.validation_epoch == 0:
            val_score, val_loss = model_validation(
                args, model, processor, validation_loader, device, logger
            )

            if early_stopper.early_stop(val_loss, val_score):
                logger.info(
                    'Early stopping: Validation loss is higher for several epochs, exit training'
                )
                return model

            if getattr(early_stopper, 'save_model'):
                save_model(args, model, processor)

                logger.info('Trained model save is done')

    return model
