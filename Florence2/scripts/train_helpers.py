import os

import torch
from eval_model import model_validation
from model import get_dtype, save_model


class EarlyStopper:
    def __init__(self, patience=5, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.best_scores = {}
        self.counter = 0
        self.save_model = False
        self.min_validation_loss = float('inf')
        self.max_validation_complete_accuracy = -1

    def early_stop(self, validation_loss, validation_score):
        if validation_score['complete'] - self.min_delta > self.max_validation_complete_accuracy:
            self.max_validation_complete_accuracy = validation_score['complete']
            self.min_validation_loss = validation_loss
            self.best_scores = validation_score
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
    scheduler,
    train_loader,
    validation_loader,
    test_loader,
    device,
    logger,
    prediction_logger,
):
    step = 0
    early_stopper = EarlyStopper(patience=args.patience, min_delta=args.min_delta)
    for epoch in range(1, args.epoch + 1):
        logger.info(f'Training @ Epoch: {epoch}')
        optimizer.zero_grad()
        training_loss = 0
        model.train()
        for inputs, labels, _ in train_loader:
            step += 1

            input_ids = inputs.input_ids.to(device)
            # attention_mask=inputs.attention_mask.to(device)
            pixel_values = inputs.pixel_values.to(device, get_dtype(args))
            labels = labels.to(device)

            outputs = model(input_ids=input_ids, pixel_values=pixel_values, labels=labels)
            loss = outputs.loss
            loss.backward()
            training_loss += loss.item()
            scheduler.step()
            # logger.info(f'step: {step} - Training loss: {loss.item()}')
            # torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            if (step % args.accumulation_steps) == 0:
                for param in model.parameters():
                    if param.grad is not None:
                        param.grad /= args.accumulation_steps
                optimizer.step()
                optimizer.zero_grad()
            torch.cuda.empty_cache()
        epoch_loss = training_loss / len(train_loader)
        logger.info(f'Epoch: {epoch} - training loss: {epoch_loss}')
        if (epoch) % args.validation_epoch == 0:
            val_score, val_loss, val_predictions = model_validation(
                args, model, processor, validation_loader, device, epoch, prediction_logger, logger
            )

            for metric, score in val_score.items():
                logger.info(f'Metric: {metric} : {score}')
            mlflow.log_metric("validation_loss", val_loss, step=epoch)
            if early_stopper.early_stop(val_loss, val_score):
                logger.info(
                    'Early stopping: Validation loss is higher for several epochs, exit training'
                )
                return model

            if getattr(early_stopper, 'save_model'):
                save_model(args, model, processor)
                save_predictions(args, val_predictions, 'final_val_predictions.jsonl')

                logger.info('Trained model save is done')

    return model
