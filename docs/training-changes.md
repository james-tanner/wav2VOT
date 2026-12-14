# Changes to training since publication

This document describes the training loss added to _wav2VOT_ after publication.

**In short**
- Models can now be trained with a **CRF loss** (`--loss ce_crf`), which trains
  the model on the same decision the default Viterbi decoder makes. It is the
  **default for new models**.
- On a 37,954-token evaluation set from the CSJ, two models trained identically
  apart from the loss show that the CRF loss **substantially improves lenition
  boundaries** (mean absolute error −0.6 ms at onset, −1.4 ms at offset), slightly
  improves closure onset and voicing onset, and makes negligible differences
  elsewhere.
- **The published models are unchanged.** They were trained with the original
  loss (`ce_ctc`), which remains available. Finetuning a published model keeps
  its original loss automatically.

## The losses

The model labels every ~1 ms frame of a clip as window (none), closure, VOT or
lenition.

- **`ce_ctc`** (the published models): framewise cross-entropy (with label
  smoothing 0.1) plus 0.05 × a CTC loss. The model has 5 output classes: the 4
  labels and a CTC blank. Each frame's cross-entropy is computed independently.
- **`ce_crf`** (new default): the same framewise cross-entropy plus a CRF loss
  (weight set with `--crf_weight`, default 1.0). The model has 4 output classes;
  there is no CTC blank.

The CRF loss is the negative log-probability of the annotated frame labelling
among all labellings the decoding grammar allows (window → [closure →] VOT →
window, or window → lenition → window), per frame. Where the cross-entropy
teaches each frame separately, the CRF loss teaches the model to make the
correct labelling win among valid labellings, which is exactly the decision the
Viterbi decoder makes at prediction time. Tokens whose annotated labelling does
not fit the grammar (e.g. a zero-length VOT) receive only the cross-entropy;
the training log reports the share of tokens used (`crf_tokens_used`). In the
evaluation below, every training token fitted the grammar.

## Evaluation

**Setup.** Two models trained with identical data and settings, differing only
in the loss:
- Training: 151,812 stop tokens from the Corpus of Spontaneous Japanese (CSJ);
  evaluation: 37,954 held-out tokens
- Clips prepared with 0.1–0.6 s windows on either side of each stop
- Batch size 64 with 4 gradient-accumulation steps (256 tokens per update),
  10 epochs, learning rate 1e-5; evaluation and checkpointing every 200
  updates, keeping the checkpoint with the best framewise F1 on the evaluation
  set
- Predictions decoded with the default Viterbi decoder

Boundary errors are predicted minus annotated time, in ms. A boundary is scored
when both models predict a stop of the same kind as the annotation, so both
models are compared on the same tokens. Confidence intervals come from a paired
bootstrap (1,000 resamples) over the 201 recordings in the evaluation set:
whole recordings are resampled, so the intervals account for tokens from the
same recording not being independent.

**Caveats.** Each loss was trained once, so the intervals reflect uncertainty
from the choice of evaluation tokens and recordings, not variation between
training runs. Small differences (e.g. a few hundredths of a millisecond) are
within what a different random seed could produce and should not be read as
meaningful. The evaluation set was split from the training data by token, not
by speaker, and was also used to select checkpoints, so absolute accuracy is
likely optimistic for new speakers and corpora; the comparison between losses
is unaffected, since both models were treated identically.

### Boundary accuracy

Differences are CRF − CTC: negative mean absolute errors and positive "within 5 ms"
values favour the CRF loss.

| Boundary | Tokens | Mean absolute error: CTC → CRF | CRF − CTC (95% CI) | Within 5 ms: CTC → CRF | Bias: CTC → CRF |
|---|---|---|---|---|---|
| Lenition onset | 8,455 | 4.61 → 3.98 | **−0.63** (−0.72, −0.55) | 63.3% → 72.0% | +2.50 → +0.06 |
| Lenition offset | 8,455 | 5.48 → 4.12 | **−1.36** (−1.44, −1.28) | 57.6% → 70.1% | −4.66 → −2.24 |
| Closure onset | 26,059 | 3.92 → 3.76 | **−0.16** (−0.20, −0.13) | 73.1% → 75.7% | +0.15 → +0.43 |
| Voicing onset (VOT offset) | 26,582 | 1.90 → 1.83 | −0.07 (−0.09, −0.05) | 93.8% → 94.2% | −0.76 → −0.79 |
| Burst (VOT onset) | 26,582 | 1.66 → 1.70 | +0.04 (+0.02, +0.07) | 94.3% → 94.4% | −0.16 → −0.50 |
| VOT duration | 26,582 | 2.50 → 2.43 | −0.07 (−0.09, −0.04) | | −0.60 → −0.29 |
| Closure duration | 26,059 | 4.53 → 4.42 | −0.11 (−0.15, −0.06) | | −0.29 → −0.93 |

### Lenition classification

| | CTC | CRF | CRF − CTC (95% CI) |
|---|---|---|---|
| Accuracy | 0.934 | 0.934 | −0.001 (−0.002, 0.000) |
| Precision | 0.848 | 0.852 | +0.005 (+0.001, +0.008) |
| Recall | 0.904 | 0.893 | −0.011 (−0.015, −0.007) |
| F1 | 0.875 | 0.872 | −0.003 (−0.005, 0.000) |

### Summary

- **Lenition boundaries improve substantially:** mean absolute error falls by
  0.6 ms (onset) and 1.4 ms (offset), the share within 5 ms rises by 9 and 12
  percentage points, and the biases move towards zero. These differences are
  several times larger than any other in the evaluation.
- **Closure onset improves slightly,** mostly at tight tolerances (within 2 ms:
  38.8% → 43.7%), with slightly more large errors (within 20 ms: 99.4% → 99.0%).
- **Voicing onset and durations improve marginally;** the burst is marginally
  worse. These differences are a few hundredths of a millisecond and not
  practically meaningful.
- **Lenition classification is essentially unchanged:** the CRF model labels
  slightly fewer tokens as lenited (higher precision, lower recall), with equal
  F1.

Both models predicted exactly one well-formed stop for every token.

## Using the losses

- **New models** are trained with `ce_crf` by default.
- **Finetuning** (`--base_model`) uses the base model's own loss unless `--loss`
  is given: models trained with this version record their loss in
  `config.json`, and models that don't (such as the published ones) are
  recognised by their number of output classes (5 for `ce_ctc`, 4 for
  `ce_crf`). A model can only be finetuned with the loss matching its number of
  output classes.
- **To reproduce the published training recipe**, use `--loss ce_ctc`.

Models trained with either loss work with every decoder in `vot_predict.py`.
