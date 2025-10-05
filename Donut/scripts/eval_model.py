import json

import torch


def generate_predictions(args, model, processor, data_loader, device):
    with torch.inference_mode():
        score = {}
        predictions = []
        n_samples = 0
        n_batches = 0
        loss = 0.0
        for pixel_values, labels, files_name in data_loader:
            pixel_values = pixel_values.to(device)
            labels = labels.to(device)
            batch_size = pixel_values.shape[0]
            n_samples += batch_size
            n_batches += 1
            decoder_input_ids = torch.full(
                (batch_size, 1), model.config.decoder_start_token_id, device=device
            )

            outputs = model.generate(
                pixel_values,
                decoder_input_ids=decoder_input_ids,
                max_length=args.max_length,
                early_stopping=True,
                pad_token_id=processor.tokenizer.pad_token_id,
                eos_token_id=processor.tokenizer.eos_token_id,
                use_cache=True,
                num_beams=1,
                bad_words_ids=[[processor.tokenizer.unk_token_id]],
                return_dict_in_generate=True,
                output_scores=True,
            )
            loss += model(pixel_values, labels=labels)['loss'].item()

            # predictions = processor.batch_decode(outputs.sequences)
            start_token_id = model.config.decoder_start_token_id
            predictions_dict = batch_decode_prob(outputs, files_name, processor, start_token_id)

            for lab, pred in zip(labels, predictions_dict):
                # parsed_pred = processor.token2json(pred)
                parsed_pred = pred
                lab = [labi for labi in lab if labi != -100]  # Remove ignore ids from label
                parsed_lab = processor.decode(lab)
                parsed_lab = dict(sorted(processor.token2json(parsed_lab).items()))

                score = compute_score(score, parsed_lab, parsed_pred)
                pred_print = print_pred_conf(parsed_pred, parsed_lab)
                predictions.append(pred_print)

        final_score = normalize_score(score, n_samples)
        final_loss = loss / n_batches
    return final_score, final_loss, predictions


def model_validation(
    args, model, processor, validation_loader, device, epoch, prediction_logger, logger
):
    with torch.inference_mode():
        score = {}
        predictions = []
        n_samples = 0
        n_batches = 0
        loss = 0.0
        prediction_logger.info(f'---EPOCH: {epoch}---')
        for pixel_values, labels, files_name in validation_loader:
            pixel_values = pixel_values.to(device)
            labels = labels.to(device)
            batch_size = pixel_values.shape[0]
            n_samples += batch_size
            n_batches += 1
            decoder_input_ids = torch.full(
                (batch_size, 1), model.config.decoder_start_token_id, device=device
            )

            outputs = model.generate(
                pixel_values,
                decoder_input_ids=decoder_input_ids,
                max_length=args.max_length,
                early_stopping=True,
                pad_token_id=processor.tokenizer.pad_token_id,
                eos_token_id=processor.tokenizer.eos_token_id,
                use_cache=True,
                num_beams=1,
                bad_words_ids=[[processor.tokenizer.unk_token_id]],
                return_dict_in_generate=True,
                output_scores=True,
            )
            loss += model(pixel_values, labels=labels)['loss'].item()

            # predictions = processor.batch_decode(outputs.sequences)
            start_token_id = model.config.decoder_start_token_id
            predictions_dict = batch_decode_prob(outputs, files_name, processor, start_token_id)

            for lab, pred in zip(labels, predictions_dict):
                # parsed_pred = processor.token2json(pred)
                parsed_pred = pred
                lab = [labi for labi in lab if labi != -100]  # Remove ignore ids from label
                parsed_lab = processor.decode(lab)
                parsed_lab = dict(sorted(processor.token2json(parsed_lab).items()))

                score = compute_score(score, parsed_lab, parsed_pred)
                pred_print = print_pred_conf(parsed_pred, parsed_lab)
                prediction_logger.info(pred_print)
                predictions.append(pred_print)

                # print(f"Prediction: {parsed_pred}")
                # print(f"Anwsers: {parsed_lab}")

        val_score = normalize_score(score, n_samples)
        val_loss = loss / n_batches
        logger.info(f'Validation score: {json.dumps(val_score, indent=2)}')
        logger.info(f'Validation loss: {val_loss}')
    return val_score, val_loss, predictions


def batch_decode_prob(outputs, files_name, processor, start_token_id):
    return [
        decode_prob(seq, conf, fname, processor, start_token_id)
        for seq, conf, fname in zip(
            outputs.sequences, torch.stack(outputs.scores, dim=1), files_name
        )
    ]


def get_prob(seq, conf, processor, start_token_id):
    s_index = (seq == start_token_id).nonzero()[0].item()
    e_index = (seq == processor.tokenizer.eos_token_id).nonzero()[0].item()
    gen_sequence = seq[s_index + 1 : e_index]  # Remove BOS and EOS tokens
    probs = conf.softmax(-1)  # conv to probality distribution (cumsum=1)
    gen_probs = torch.gather(probs, 1, gen_sequence[:, None]).squeeze(
        -1
    )  # get the corresponding token"s score
    return gen_sequence, gen_probs


def decode_prob(seq, conf, fname, processor, start_token_id):
    def fill_dict(key, s_index, e_index):
        ans_dict = {}
        if e_index - s_index > 1:
            value_tokens = processor.tokenizer.convert_ids_to_tokens(
                gen_seq[s_index + 1 : e_index]
            )
            value = processor.tokenizer.convert_tokens_to_string(value_tokens)
            conf_value = (
                sum(gen_prob[s_index + 1 : e_index]) / len(gen_prob[s_index + 1 : e_index])
            ).item()
        else:
            value = ''
            conf_value = gen_prob[e_index].item()
        ans_dict[key] = {}
        ans_dict[key]["text"] = value
        ans_dict[key]["conf"] = conf_value
        return ans_dict

    parsed_dict = {}
    added_tokens = {
        'token1': {'start': 57525, 'stop': 57526},
        'token2': {'start': 57527, 'stop': 57528},
        'token3': {'start': 57529, 'stop': 57530},
    }

    gen_seq, gen_prob = get_prob(seq, conf, processor, start_token_id)

    parsed_dict['fname'] = fname

    for token in added_tokens.keys():
        s_index = (gen_seq == added_tokens[token]['start']).nonzero()
        s_index = s_index[0].item() if s_index.numel() else None
        e_index = (gen_seq == added_tokens[token]['stop']).nonzero()
        e_index = e_index[0].item() if e_index.numel() else None
        if s_index is not None and e_index is not None:
            parsed_dict.update(fill_dict(token, s_index, e_index))
    return dict(sorted(parsed_dict.items()))


def compute_score(score, target, prediction):
    if 'complete' not in score.keys():
        score['complete'] = 0
    correct_keys = 0
    for key in target.keys():
        if key not in score.keys():
            score[key] = 0
        predic_val = prediction[key]['text'] if key in prediction.keys() else False
        score[key] += target[key] == predic_val
        correct_keys += target[key] == predic_val
    if correct_keys and (correct_keys / len(target.keys()) == 1):
        score['complete'] += 1
    return score


def normalize_score(score, numsample):
    for key in score.keys():
        score[key] = 100 * score[key] / numsample
    score['number_samples'] = numsample
    return score


def print_pred_conf(parsed_pred, parsed_lab):
    parsed_res = {}
    parsed_res['fname'] = parsed_pred['fname']
    for key in parsed_lab.keys():
        if key in parsed_pred.keys():
            parsed_res[key] = parsed_pred[key]
            parsed_res[key]['correct'] = parsed_pred[key]['text'] == parsed_lab[key]
        else:
            parsed_res[key] = {}
        parsed_res[key]['label'] = parsed_lab[key]
    return json.dumps(parsed_res)
