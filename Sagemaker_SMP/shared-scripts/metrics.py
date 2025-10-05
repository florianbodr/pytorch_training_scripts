"""Metrics computation"""
import re
from logging_utils import get_logger

_logger = get_logger()


def text2dict(text: str, result: dict = {}):
    res = re.search(r"<(.*?)>", text)
    if res is not None:
        key = res.group(1)
        text = text.replace(res.group(0), "", 1)
        value = re.split(r"<(.*?)>", text)[0]
        text = text.replace(value, "", 1)
    else:
        return result
    if len(text) > 0:
        result.update(text2dict(text, result = result))
    else:
        pass
    value = value.replace(' ', '')  # Remove spaces in field value
    result.update({key: value})
    return result


def compute_accuracy(args, score, target, parsed_pred):
    prediction = text2dict(parsed_pred, {})
    target = text2dict(target, {})
    if args.verbosity == 'prediction':
        _logger.info(f"Prediction: {dict(sorted(prediction.items()))}")
        _logger.info(f"Answer: {dict(sorted(target.items()))}")
    if 'complete' not in score.keys(): score['complete'] = 0
    correct_keys = 0
    for key in target.keys():
        if key not in score.keys(): score[key] = 0
        predic_val = prediction[key] if key in prediction.keys() else False
        score[key] += (target[key] == predic_val)
        correct_keys += (target[key] == predic_val)
    if correct_keys/len(target.keys()) == 1: score['complete'] += 1
    return score


def compute_score(args, targets, predictions):
    score = {}
    for target, prediction in zip(targets, predictions):
        score = compute_accuracy(args, score, target, prediction)
    normalized_score = normalize_score(score, len(targets))
    return normalized_score


def normalize_score(score, numsample):
    for key in score.keys():
        score[key] = '{:.3f} %'.format(100*score[key]/numsample)
    score['# of test samples'] = numsample
    return score