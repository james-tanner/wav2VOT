"""
   Run with python -m tests.test_trainer
"""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import TrainingArguments, Wav2Vec2Config

from model.classifier import Wav2VOT
from model.collator import Wav2VOTDataCollator
from model.crf import GrammarCRFLoss
from model.trainer import Wav2VOTTrainer, NUM_LABELS, DEFAULT_LOSS, loss_for_config
from scripts.vot_train import resolve_loss

REPO_ROOT = Path(__file__).resolve().parents[1]
W, C, V, L = 0, 1, 2, 3


def tiny_model(num_labels):
    '''
    A small Wav2VOT with the real feature-encoder strides (1 ms frames)
    '''
    torch.manual_seed(0)
    config = Wav2Vec2Config(
        hidden_size = 32, num_hidden_layers = 1, num_attention_heads = 2, intermediate_size = 64,
        conv_dim = (32, 32, 32, 32), conv_stride = (2, 2, 2, 2), conv_kernel = (5, 5, 5, 5),
        num_conv_pos_embeddings = 16, num_conv_pos_embedding_groups = 2,
        num_labels = num_labels, mask_time_prob = 0.0, mask_feature_prob = 0.0, pad_token_id = -100,
    )
    model = Wav2VOT(config)
    model.eval()        ## no dropout, so losses can be recomputed exactly
    return model


def make_batch():
    '''
    Two clips of different lengths with framewise labels (1 per ms)
    '''
    torch.manual_seed(1)
    labels = [[W] * 30 + [C] * 40 + [V] * 20 + [W] * 30,
              [W] * 30 + [L] * 25 + [W] * 45]
    features = [{"input_values": torch.randn(len(l) * 16), "labels": torch.tensor(l)} for l in labels]
    return Wav2VOTDataCollator()(features)


def make_trainer(model, loss_type, crf_weight = 1.0):
    out = tempfile.mkdtemp()
    args = TrainingArguments(output_dir = out, use_cpu = True, report_to = "none")
    return Wav2VOTTrainer(model = model, args = args, loss_type = loss_type, crf_weight = crf_weight), out


def frame_labels(inputs, num_frames):
    ## the trainer's label interpolation to the model's frame count
    labels = F.interpolate(inputs["labels"].unsqueeze(1).float(), size = num_frames, mode = "nearest")
    return labels.squeeze(1).long()

############
## LOSSES ##
############

def test_ce_ctc_loss_unchanged():
    ## framewise cross-entropy (label smoothing 0.1) + 0.05 * CTC, as for the published models
    model = tiny_model(NUM_LABELS["ce_ctc"])
    trainer, out = make_trainer(model, "ce_ctc")
    try:
        inputs = make_batch()
        loss = trainer.compute_loss(model, inputs)

        with torch.no_grad():
            outputs = model(**inputs)
        logits = outputs["logits"]
        labels = frame_labels(inputs, logits.shape[1])
        ce = nn.CrossEntropyLoss(ignore_index = -100, label_smoothing = 0.1)(logits.reshape(-1, 5), labels.reshape(-1))
        ctc = nn.CTCLoss(blank = 4, zero_infinity = True)(
            F.log_softmax(logits, -1).permute(1, 0, 2), inputs["seq_targets"], outputs["logit_lengths"], inputs["target_lengths"])
        assert torch.isclose(loss, ce + 0.05 * ctc)
    finally:
        shutil.rmtree(out)


def test_ce_crf_loss():
    model = tiny_model(NUM_LABELS["ce_crf"])
    trainer, out = make_trainer(model, "ce_crf", crf_weight = 0.5)
    try:
        inputs = make_batch()
        loss = trainer.compute_loss(model, inputs)

        with torch.no_grad():
            logits = model(**inputs)["logits"]
        labels = frame_labels(inputs, logits.shape[1])
        ce = nn.CrossEntropyLoss(ignore_index = -100, label_smoothing = 0.1)(logits.reshape(-1, 4), labels.reshape(-1))
        crf, n_used = GrammarCRFLoss()(logits, labels)
        assert n_used == 2
        assert torch.isclose(loss, ce + 0.5 * crf)
    finally:
        shutil.rmtree(out)


def test_ce_crf_gradients():
    model = tiny_model(NUM_LABELS["ce_crf"])
    model.train()
    trainer, out = make_trainer(model, "ce_crf")
    try:
        loss = trainer.compute_loss(model, make_batch())
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        assert model.classifier.weight.grad.abs().sum() > 0
    finally:
        shutil.rmtree(out)


def test_unknown_loss_rejected():
    model = tiny_model(4)
    try:
        make_trainer(model, "ce_mystery")
    except ValueError as e:
        assert "Unknown loss" in str(e)
        return
    raise AssertionError("unknown loss accepted")

#######################
## CHOOSING THE LOSS ##
#######################

def test_default_loss_is_crf():
    assert DEFAULT_LOSS == "ce_crf"
    assert resolve_loss() == "ce_crf"


def test_loss_for_config():
    ## a recorded loss_type wins; otherwise the number of output classes decides
    assert loss_for_config(Wav2Vec2Config(num_labels = 5, loss_type = "ce_ctc")) == "ce_ctc"
    assert loss_for_config(Wav2Vec2Config(num_labels = 4, loss_type = "ce_crf")) == "ce_crf"
    assert loss_for_config(Wav2Vec2Config(num_labels = 5)) == "ce_ctc"     ## published models
    assert loss_for_config(Wav2Vec2Config(num_labels = 4)) == "ce_crf"
    try:
        loss_for_config(Wav2Vec2Config(num_labels = 3))
    except ValueError as e:
        assert "--loss" in str(e)
    else:
        raise AssertionError("3-class model accepted")


def test_finetuning_uses_base_model_loss():
    folder = Path(tempfile.mkdtemp())
    try:
        ## a published-style model: 5 classes, no recorded loss_type
        tiny_model(NUM_LABELS["ce_ctc"]).save_pretrained(folder / "published")
        crf_model = tiny_model(NUM_LABELS["ce_crf"])
        crf_model.config.loss_type = "ce_crf"
        crf_model.save_pretrained(folder / "crf")

        assert resolve_loss(None, folder / "published") == "ce_ctc"
        assert resolve_loss(None, folder / "crf") == "ce_crf"
        ## an explicit --loss wins
        assert resolve_loss("ce_crf", folder / "published") == "ce_crf"
    finally:
        shutil.rmtree(folder)


#########
## CLI ##
#########

def run_vot_train(*args):
    return subprocess.run([sys.executable, "-m", "scripts.vot_train", *map(str, args), "--use_cpu"],
                          cwd = REPO_ROOT, capture_output = True, text = True, timeout = 300)


def make_dataset():
    folder = Path(tempfile.mkdtemp())
    folder.joinpath("wavs").mkdir()
    pd.DataFrame({"obs_id": [f"A01F{i:04d}" for i in range(10)], "closure_start": 0.03,
                  "vot_start": 0.07, "vot_end": 0.09,
                  "lenition": [i % 2 for i in range(10)]}).to_csv(folder / "data.csv", index = False)
    return folder


def test_cli_ignore_lenition_check_continues():
    ## with only plain tokens, --ignore_lenition_check gets past the check: the run then
    ## reaches the base-model check (exit 2) instead of stopping at the lenition check (exit 1)
    folder = make_dataset()
    try:
        data = pd.read_csv(folder / "data.csv")
        data["lenition"] = 0
        data.to_csv(folder / "data.csv", index = False)
        tiny_model(NUM_LABELS["ce_ctc"]).save_pretrained(folder / "base")
        result = run_vot_train(folder, folder / "checkpoints", "--loss", "ce_crf", "--base_model", folder / "base",
                               "--ignore_lenition_check")
        assert result.returncode == 2, result.stdout[-2000:] + result.stderr[-2000:]
        assert "all labelled tokens are plain" in result.stdout
        assert "needs 4" in result.stderr
    finally:
        shutil.rmtree(folder)


def test_cli_crf_weight_needs_ce_crf():
    folder = make_dataset()
    try:
        result = run_vot_train(folder, folder / "checkpoints", "--loss", "ce_ctc", "--crf_weight", "0.5")
        assert result.returncode == 2, result.stderr[-2000:]
        assert "--crf_weight only applies to the ce_crf loss" in result.stderr
    finally:
        shutil.rmtree(folder)


def test_cli_crf_weight_rejected_when_finetuning_ctc_model():
    ## finetuning a published (ce_ctc) model without --loss keeps ce_ctc, so --crf_weight is an error
    folder = make_dataset()
    try:
        tiny_model(NUM_LABELS["ce_ctc"]).save_pretrained(folder / "base")
        result = run_vot_train(folder, folder / "checkpoints", "--base_model", folder / "base", "--crf_weight", "0.5")
        assert result.returncode == 2, result.stderr[-2000:]
        assert "the loss here is ce_ctc" in result.stderr
    finally:
        shutil.rmtree(folder)


def test_cli_base_model_must_match_loss():
    ## a 5-class (ce_ctc) model cannot be finetuned with the 4-class ce_crf loss
    folder = make_dataset()
    try:
        tiny_model(NUM_LABELS["ce_ctc"]).save_pretrained(folder / "base")
        result = run_vot_train(folder, folder / "checkpoints", "--loss", "ce_crf", "--base_model", folder / "base")
        assert result.returncode == 2, result.stderr[-2000:]
        assert "needs 4" in result.stderr
    finally:
        shutil.rmtree(folder)


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_") and callable(fn)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
