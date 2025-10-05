import json
import re

import torch
from model import get_dtype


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


def token2dict(task_token, tokendict: dict) -> dict:
    result = {}
    text = tokendict[task_token]
    result = text2dict(text, result)
    return result


def text2dict(text: str, result: dict = {}) -> dict:
    res = re.search(r"<s_(.*?)>", text)
    if res is not None:
        key = res.group(1)
        re_search = re.search(rf"<s_{key}>(.*?)</s_{key}>", text)
        if re_search is not None:
            value = re_search.group(1)
            text = text.replace(re_search.group(0), "", 1)
        else:
            value = None
            text = text.replace(res.group(0), '')
    else:
        return result
    if len(text) > 0:
        result.update(text2dict(text, result=result))
    else:
        pass
    if value is not None:
        value = value.replace(' ', '')
        result.update({key: value})
    return result


def batch_decode_prob(outputs, files_name, processor, start_token_id):
    return [
        decode_prob(seq, conf, fname, processor, start_token_id)
        for seq, conf, fname in zip(
            outputs.sequences, torch.stack(outputs.scores, dim=1), files_name
        )
    ]


def get_prob(seq, conf, start_token_id):
    s_index = (seq == start_token_id).nonzero()[0].item()
    gen_sequence = seq[s_index + 1 :]  # Remove BOS token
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
        'token1': {'start': 51289, 'stop': 51290},
        'token2': {'start': 51291, 'stop': 51292},
        'token3': {'start': 51293, 'stop': 51294},
    }

    gen_seq, gen_prob = get_prob(seq, conf, start_token_id)

    parsed_dict['fname'] = fname

    for token in added_tokens:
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
    return score


def generate_predictions(args, model, processor, data_loader, device):
    with torch.inference_mode():
        score = {}
        predictions = []
        n_samples = 0
        n_batches = 0
        loss = 0.0
        for inputs, labels, files_name in data_loader:
            input_ids = inputs.input_ids.to(device)
            # attention_mask=inputs.attention_mask.to(device)
            pixel_values = inputs.pixel_values.to(device, get_dtype(args))
            labels = labels.to(device)
            batch_size = pixel_values.shape[0]
            n_samples += batch_size
            n_batches += 1

            outputs = model.generate(
                input_ids=input_ids,
                pixel_values=pixel_values,
                max_new_tokens=args.max_length,
                num_beams=1,
                return_dict_in_generate=True,
                output_scores=True,
                early_stopping=False,
                do_sample=False,
            )
            loss += model(input_ids=input_ids, pixel_values=pixel_values, labels=labels)[
                'loss'
            ].item()

            """generated_text = processor.batch_decode(
                outputs,
                skip_special_tokens=False)"""
            start_token_id = processor.tokenizer.eos_token_id  # BOS token is 2
            predictions_dict = batch_decode_prob(outputs, files_name, processor, start_token_id)

            for lab, pred in zip(labels, predictions_dict):
                """pred = processor.post_process_generation(
                    pred,
                    task=args.task_token,
                    image_size=(pixel_values.shape[2], pixel_values.shape[3])
                )"""
                # parsed_pred = token2dict(args.task_token, pred)
                lab = [labi for labi in lab if labi != -100]  # Remove ignore ids from label
                parsed_lab = processor.decode(lab)
                parsed_lab = dict(sorted(text2dict(parsed_lab).items()))

                score = compute_score(score, parsed_lab, pred)
                pred_print = print_pred_conf(pred, parsed_lab)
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
        for inputs, labels, files_name in validation_loader:
            input_ids = inputs.input_ids.to(device)
            # attention_mask=inputs.attention_mask.to(device)
            pixel_values = inputs.pixel_values.to(device, get_dtype(args))
            labels = labels.to(device)
            batch_size = pixel_values.shape[0]
            n_samples += batch_size
            n_batches += 1

            outputs = model.generate(
                input_ids=input_ids,
                pixel_values=pixel_values,
                max_new_tokens=args.max_length,
                num_beams=1,
                return_dict_in_generate=True,
                output_scores=True,
                early_stopping=False,
                do_sample=False,
            )
            loss += model(input_ids=input_ids, pixel_values=pixel_values, labels=labels)[
                'loss'
            ].item()

            """generated_text = processor.batch_decode(
                outputs,
                skip_special_tokens=False)"""
            start_token_id = processor.tokenizer.eos_token_id  # BOS token is 2
            predictions_dict = batch_decode_prob(outputs, files_name, processor, start_token_id)

            for lab, pred in zip(labels, predictions_dict):
                """pred = processor.post_process_generation(
                    pred,
                    task=args.task_token,
                    image_size=(pixel_values.shape[2], pixel_values.shape[3])
                )"""
                # parsed_pred = token2dict(args.task_token, pred)
                lab = [labi for labi in lab if labi != -100]  # Remove ignore ids from label
                parsed_lab = processor.decode(lab)
                parsed_lab = dict(sorted(text2dict(parsed_lab).items()))

                score = compute_score(score, parsed_lab, pred)
                pred_print = print_pred_conf(pred, parsed_lab)

                prediction_logger.info(pred_print)
                predictions.append(pred_print)
                # logger.info(f"Anwsers: {parsed_lab}")

        val_score = normalize_score(score, n_samples)
        val_loss = loss / n_batches
        logger.info(f'Validation score: {json.dumps(val_score, indent=2)}')
        logger.info(f'Validation loss: {val_loss}')
    return val_score, val_loss, predictions
