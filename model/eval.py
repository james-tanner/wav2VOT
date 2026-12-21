import torch
import torch.nn.functional as F
import numpy as np

from sklearn.metrics import accuracy_score, f1_score
from jiwer import wer

def convert_to_sequence(seq, blank_id=4):
    '''
    convert framewise labels into single sequence
    (removing adjacent duplicates)
    '''
    sequence = []
    prev = None
    for token in seq:
        if token != blank_id and token != prev:
            sequence.append(str(token))
        prev = token
    return sequence

def compute_sequence_wer(preds, labels):
    # Ensure 2D shape (B, T)
    if preds.ndim == 1:
        preds = preds[np.newaxis, :]
        labels = labels[np.newaxis, :]

    wers = []
    for p_seq, l_seq in zip(preds, labels):
        p_clean = convert_to_sequence(p_seq[p_seq != -100])
        l_clean = convert_to_sequence(l_seq[l_seq != -100])

        p_str = " ".join(map(str, p_clean))
        l_str = " ".join(map(str, l_clean))

        wers.append(wer(l_str, p_str))

    return float(np.mean(wers))

def compute_eval_metrics(pred):
    ## keep framewise logits (other outputs: lengths, frame labels)
    logits = pred.predictions[0]
    logits = torch.tensor(logits)

    ## reshape predictions to framewise class logits
    batch_size, _, num_classes = logits.shape
    logits = logits.view(batch_size, -1, num_classes)

    ## Get predicted classes (highest logits)
    preds = logits.argmax(dim=-1)

    ## convert reference labels to tensor
    labels = torch.tensor(pred.label_ids)

    ## Interpolate labels to match sequence length (if needed)
    if labels.shape[1] != logits.shape[1]:
        labels = labels.unsqueeze(1).float()  # (batch_size, 1, original_length)
        labels = F.interpolate(labels, size=logits.shape[1], mode="nearest").squeeze(1).long()
    assert preds.shape == labels.shape, f"Shape mismatch: {preds.shape} vs {labels.shape}"

    ## Mask out padding (-100)
    active_indices = labels != -100

    ## Flatten to 1D for scikit-learn compatibility
    preds = preds[active_indices].cpu().numpy()
    labels = labels[active_indices].cpu().numpy()

    ## calculate metrics
    accuracy = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average = "macro")
    avg_wer = compute_sequence_wer(preds, labels)

    return {
        "framewise_accuracy": round(accuracy, 3),
        "framewise_f1" : round(f1, 3),
        "sequence_wer": round(avg_wer, 3),
    }


######################################
## DECODED BOUNDARIES AND SEQUENCES ##
######################################

## metrics that can select the best checkpoint, and whether higher is better
BEST_METRICS = {"selection_score": False, "boundary_mae": False, "sequence_error": False, "framewise_f1": True}
DEFAULT_BEST_METRIC = "selection_score"
DEFAULT_SEQUENCE_WEIGHT = 0.1
## each boundary's error is capped (in frames), so a few outliers can't decide the best checkpoint
BOUNDARY_ERROR_CAP = 20
BOUNDARY_TYPES = ["closure_onset", "burst", "voicing_onset", "lenition_onset", "lenition_offset"]

## frame classes (as in model/decoding/labels.py)
_NONE, _CLOSURE, _VOT, _LENITION = 0, 1, 2, 3


def label_boundaries(labels):
    '''
    Frame index of each boundary in a frame labelling: the first frame of
    each new segment (a voicing onset is the first frame after the VOT)
    '''
    labels = np.asarray(labels)
    boundaries = {}
    for t in np.flatnonzero(np.diff(labels)) + 1:
        current, previous = labels[t], labels[t - 1]
        if current == _CLOSURE:
            boundaries["closure_onset"] = int(t)
        elif current == _VOT:
            boundaries["burst"] = int(t)
        elif current == _LENITION:
            boundaries["lenition_onset"] = int(t)
        elif current == _NONE and previous == _VOT:
            boundaries["voicing_onset"] = int(t)
        elif current == _NONE and previous == _LENITION:
            boundaries["lenition_offset"] = int(t)
    return boundaries


def collapse(labels):
    labels = np.asarray(labels)
    return tuple(labels[np.r_[True, np.diff(labels) != 0]].tolist())


def compute_boundary_metrics(logits_list, gold_list, decoder = None,
                             sequence_weight = DEFAULT_SEQUENCE_WEIGHT, cap = BOUNDARY_ERROR_CAP):
    '''
    boundary_mae    mean absolute boundary error in frames (~ms), over the
                    boundaries both labellings have; each error capped at
                    `cap`; averaged within each boundary type, then across types
    sequence_error  percentage of tokens whose decoded sequence (e.g. none ->
                    closure -> VOT -> none) differs from the gold one
    selection_score boundary_mae + sequence_weight * sequence_error (lower is better)
    '''
    from model.crf import is_valid_labelling
    from model.decoding import ViterbiDecoder

    decoder = decoder or ViterbiDecoder()
    pairs = [(l, np.asarray(g)) for l, g in zip(logits_list, gold_list) if len(g) and is_valid_labelling(list(g))]
    n_skipped = len(gold_list) - len(pairs)
    if not pairs:
        return {"boundary_mae": float(cap), "sequence_error": 100.0,
                "selection_score": float(cap) + sequence_weight * 100.0, "boundary_tokens_skipped": n_skipped}

    predictions = decoder.decode_batch([l for l, _ in pairs])
    errors = {t: [] for t in BOUNDARY_TYPES}
    wrong_sequence = []
    for pred, (_, gold) in zip(predictions, pairs):
        pred_b, gold_b = label_boundaries(pred), label_boundaries(gold)
        for t in pred_b.keys() & gold_b.keys():
            errors[t].append(min(abs(pred_b[t] - gold_b[t]), cap))
        wrong_sequence.append(collapse(pred) != collapse(gold))

    per_type = {t: float(np.mean(e)) for t, e in errors.items() if e}
    ## with no matched boundaries at all, count the worst case
    boundary_mae = float(np.mean(list(per_type.values()))) if per_type else float(cap)
    sequence_error = 100.0 * float(np.mean(wrong_sequence))

    metrics = {
        "boundary_mae": round(boundary_mae, 3),
        "sequence_error": round(sequence_error, 3),
        "selection_score": round(boundary_mae + sequence_weight * sequence_error, 3),
    }
    for t in BOUNDARY_TYPES:
        if t in per_type:
            metrics[f"boundary_mae_{t}"] = round(per_type[t], 3)
    metrics["boundary_tokens_skipped"] = n_skipped
    return metrics


def make_compute_metrics(sequence_weight = DEFAULT_SEQUENCE_WEIGHT, cap = BOUNDARY_ERROR_CAP):
    def compute_metrics(pred):
        metrics = compute_eval_metrics(pred)
        if len(pred.predictions) < 3:
            return metrics
        logits, frame_labels = pred.predictions[0], pred.predictions[2]
        logits_list, gold_list = [], []
        for token_logits, token_labels in zip(logits, frame_labels):
            ## frames beyond the token's labels are padding
            n = int((token_labels != -100).sum())
            logits_list.append(token_logits[:n])
            gold_list.append(token_labels[:n])
        metrics.update(compute_boundary_metrics(logits_list, gold_list, sequence_weight = sequence_weight, cap = cap))
        return metrics
    return compute_metrics
