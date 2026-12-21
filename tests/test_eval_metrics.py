"""
Tests for the decoded boundary/sequence eval metrics (model/eval.py) and how
training uses them. Run from the repo root with either

    python -m pytest tests/test_eval_metrics.py
    python -m tests.test_eval_metrics
"""

import shutil
import tempfile

import numpy as np
import torch
from transformers import EvalPrediction, TrainingArguments, Wav2Vec2Config

from model.classifier import Wav2VOT
from model.collator import Wav2VOTDataCollator
from model.eval import (BEST_METRICS, DEFAULT_BEST_METRIC, compute_boundary_metrics, label_boundaries,
                        make_compute_metrics)
from model.trainer import Wav2VOTTrainer, NUM_LABELS

W, C, V, L = 0, 1, 2, 3


def seq(*segments):
    '''
    seq((W, 5), (C, 10), ...) -> frame labels
    '''
    return np.concatenate([[label] * n for label, n in segments])


def peaked(labels, num_classes = 4):
    '''
    Logits whose best labelling is `labels`
    '''
    logits = np.full((len(labels), num_classes), -5.0)
    logits[np.arange(len(labels)), labels] = 5.0
    return logits


PLAIN = seq((W, 30), (C, 40), (V, 20), (W, 30))
NO_CLOSURE = seq((W, 30), (V, 25), (W, 45))
LENITED = seq((W, 30), (L, 35), (W, 35))


###########################
## BOUNDARIES AND ERRORS ##
###########################

def test_label_boundaries():
    assert label_boundaries(PLAIN) == {"closure_onset": 30, "burst": 70, "voicing_onset": 90}
    assert label_boundaries(NO_CLOSURE) == {"burst": 30, "voicing_onset": 55}
    assert label_boundaries(LENITED) == {"lenition_onset": 30, "lenition_offset": 65}


def test_perfect_predictions():
    gold = [PLAIN, NO_CLOSURE, LENITED]
    metrics = compute_boundary_metrics([peaked(g) for g in gold], gold)
    assert metrics["boundary_mae"] == 0 and metrics["sequence_error"] == 0 and metrics["selection_score"] == 0


def test_shifted_boundaries():
    ## every predicted boundary 3 frames late
    gold = [PLAIN, LENITED]
    pred = [seq((W, 33), (C, 40), (V, 20), (W, 27)), seq((W, 33), (L, 35), (W, 32))]
    metrics = compute_boundary_metrics([peaked(p) for p in pred], gold)
    assert metrics["boundary_mae"] == 3
    for t in ("closure_onset", "burst", "voicing_onset", "lenition_onset", "lenition_offset"):
        assert metrics[f"boundary_mae_{t}"] == 3
    assert metrics["sequence_error"] == 0


def test_errors_capped():
    pred = seq((W, 30), (C, 10), (V, 50), (W, 30))          ## burst 30 frames early
    metrics = compute_boundary_metrics([peaked(pred)], [PLAIN], cap = 20)
    assert metrics["boundary_mae_burst"] == 20 and metrics["boundary_mae_closure_onset"] == 0


def test_wrong_sequence():
    ## gold plain, predicted lenited: a sequence error; unmatched boundaries are not in the MAE
    pred = seq((W, 32), (L, 58), (W, 30))
    metrics = compute_boundary_metrics([peaked(pred), peaked(LENITED)], [PLAIN, LENITED])
    assert metrics["sequence_error"] == 50
    assert "boundary_mae_closure_onset" not in metrics and "boundary_mae_burst" not in metrics
    assert metrics["boundary_mae"] == 0       ## only the correct lenited token's boundaries match


def test_types_weighted_equally():
    ## 9 plain tokens with perfect bursts and voicing onsets, 1 lenited token 4 frames off at both edges
    gold = [PLAIN] * 9 + [LENITED]
    pred = [PLAIN] * 9 + [seq((W, 34), (L, 35), (W, 31))]
    metrics = compute_boundary_metrics([peaked(p) for p in pred], gold)
    ## per type: closure 0, burst 0, voicing 0, lenition onset 4, offset 4 -> mean 1.6 (not 8 / 29 boundaries)
    assert metrics["boundary_mae"] == 1.6


def test_selection_score():
    pred = [seq((W, 31), (C, 40), (V, 20), (W, 29)), seq((W, 32), (L, 58), (W, 30))]
    for weight in (0.0, 0.1, 0.5):
        m = compute_boundary_metrics([peaked(p) for p in pred], [PLAIN, PLAIN], sequence_weight = weight)
        assert np.isclose(m["selection_score"], m["boundary_mae"] + weight * m["sequence_error"])


def test_invalid_gold_skipped():
    bad = seq((W, 30), (C, 40), (W, 30))                    ## closure without VOT
    metrics = compute_boundary_metrics([peaked(bad), peaked(PLAIN)], [bad, PLAIN])
    assert metrics["boundary_tokens_skipped"] == 1 and metrics["sequence_error"] == 0


def test_five_class_logits():
    ## ce_ctc models have a CTC blank column; the decoder drops it
    gold = [PLAIN, LENITED]
    metrics = compute_boundary_metrics([peaked(g, num_classes = 5) for g in gold], gold)
    assert metrics["boundary_mae"] == 0 and metrics["sequence_error"] == 0


#####################
## TRAINER METRICS ##
#####################

def test_compute_metrics_with_padded_predictions():
    ## evaluation joins batches and pads with -100; padding frames must not reach the decoder
    gold = [PLAIN, LENITED]
    T = max(len(g) for g in gold) + 25
    logits = np.full((2, T, 5), -100.0)
    frame_labels = np.full((2, T), -100)
    for i, g in enumerate(gold):
        logits[i, :len(g)] = peaked(g, num_classes = 5)
        frame_labels[i, :len(g)] = g
    lengths = np.array([len(g) for g in gold])
    pred = EvalPrediction(predictions = (logits, lengths, frame_labels), label_ids = frame_labels)
    metrics = make_compute_metrics()(pred)
    for key in ("framewise_f1", "boundary_mae", "sequence_error", "selection_score"):
        assert key in metrics
    assert metrics["boundary_mae"] == 0 and metrics["sequence_error"] == 0


def test_best_metric_directions():
    assert DEFAULT_BEST_METRIC == "selection_score"
    assert BEST_METRICS == {"selection_score": False, "boundary_mae": False, "sequence_error": False, "framewise_f1": True}


def tiny_model(num_labels):
    torch.manual_seed(0)
    config = Wav2Vec2Config(
        hidden_size = 32, num_hidden_layers = 1, num_attention_heads = 2, intermediate_size = 64,
        conv_dim = (32, 32, 32, 32), conv_stride = (2, 2, 2, 2), conv_kernel = (5, 5, 5, 5),
        num_conv_pos_embeddings = 16, num_conv_pos_embedding_groups = 2,
        num_labels = num_labels, mask_time_prob = 0.0, mask_feature_prob = 0.0, pad_token_id = -100,
    )
    return Wav2VOT(config)


def test_trainer_evaluate_reports_decoded_metrics():
    ## both losses: evaluation returns the frame labels the loss used, and the metrics come out
    torch.manual_seed(1)
    features = [{"input_values": torch.randn(len(l) * 16), "labels": torch.tensor(l)}
                for l in (PLAIN, NO_CLOSURE, LENITED, PLAIN[:110])]
    for loss_type in ("ce_crf", "ce_ctc"):
        out = tempfile.mkdtemp()
        try:
            args = TrainingArguments(output_dir = out, use_cpu = True, report_to = "none", per_device_eval_batch_size = 2)
            trainer = Wav2VOTTrainer(model = tiny_model(NUM_LABELS[loss_type]), args = args, loss_type = loss_type,
                                     data_collator = Wav2VOTDataCollator(), compute_metrics = make_compute_metrics())
            metrics = trainer.evaluate(eval_dataset = features)
            for key in ("eval_framewise_f1", "eval_boundary_mae", "eval_sequence_error", "eval_selection_score"):
                assert key in metrics, (loss_type, key)
            assert np.isfinite(metrics["eval_selection_score"])
            assert metrics["eval_boundary_tokens_skipped"] == 0
        finally:
            shutil.rmtree(out)


def test_frame_labels_match_loss_labels():
    model = tiny_model(NUM_LABELS["ce_crf"])
    batch = Wav2VOTDataCollator()([{"input_values": torch.randn(len(l) * 16), "labels": torch.tensor(l)}
                                   for l in (PLAIN, LENITED)])
    out = tempfile.mkdtemp()
    try:
        trainer = Wav2VOTTrainer(model = model, args = TrainingArguments(output_dir = out, use_cpu = True, report_to = "none"))
        _, outputs = trainer.compute_loss(model, batch, return_outputs = True)
        frames = outputs["logits"].shape[1]
        expected = torch.nn.functional.interpolate(batch["labels"].unsqueeze(1).float(), size = frames, mode = "nearest").squeeze(1).long()
        assert torch.equal(outputs["frame_labels"], expected)
    finally:
        shutil.rmtree(out)


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_") and callable(fn)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
