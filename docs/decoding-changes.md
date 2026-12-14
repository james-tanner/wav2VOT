# Changes to decoding since publication

This document outlines the changes in how _wav2vot_ converted framewise predictions into
intervals (i.e. _decoding_), and how this has been updated post-publication.

**Summary**
- _wav2VOT_ now uses **Viterbi decoding** by default. Every stop token is now decoded via a constrained grammer (window → [closure →] VOT → window, or
  window → lenition → window). This was changed because the previous method ('smoothing decoding') allowed tokens to receive malformed sequence (e.g. several VOT segments,
  or a closure with no VOT).
- This improved the predictions for 800 tokens in a 37,954-token evaluation set from the CSJ (see below).
- To reproduce outputs from earlier versions, run `vot_predict.py` with
  `--decoder smooth_legacy` and the same `--min_frame_length` as the original
  run. The legacy smoothing code is unchanged; decoding the same model
  outputs with it reproduced the earlier predictions exactly for all 37,954
  tokens of the evaluation set described below.

## Issues with the original decoding method

The original decoder (now `smooth_legacy`) took the most likely label for each
frame independently, then removed segments shorter than `--min_frame_length`
frames by merging them into the preceding segment. This had three problems.

1. Frames were labelled
   independently, so a token could receive several VOT segments
   (e.g. window → closure → VOT → closure → VOT → window), or none at all. When
   there were several segments of one type, only the last was reported, without
   warning. On the evaluation set below, 3.8% of tokens had a malformed label
   sequence and 3.1% (1,162 tokens) had no VOT or lenition segment at all.
2. Short-lag VOTs
   (e.g. in voiced stops) can be shorter than 10 ms; with
   `--min_frame_length 10`, these were merged away, sometimes leaving a token
   with no VOT.
3. A bug in handling the model's CTC blank output could split a segment in
   two and delete both halves. This bug is fixed in the `smooth` decoder; in
   practice the published model almost never predicts the blank label, so its
   effect was negligible (results for `smooth` and `smooth_legacy` are almost
   identical).

## Viterbi decoding

Instead of labelling frames independently, the Viterbi decoder chooses the
whole label sequence for a token at once: among all labellings allowed by a
simple grammar, it finds the one with the highest total probability under the
model. The grammar allows exactly three sequences:

| Sequence | Typical case |
|---|---|
| window → VOT → window | stops without a measurable closure (e.g. post-pausal) |
| window → closure → VOT → window | stops with a closure |
| window → lenition → window | lenited stops |

Every token therefore receives exactly one stop, and its boundaries are placed
where they lose the least probability under the model, rather than where
individual frame decisions happen to change. There is no minimum segment length
by default, so short VOTs are kept.

Options (see `python -m scripts.vot_predict -h`):
- `--min_dur`: minimum segment durations in frames, e.g. `--min_dur closure=5,vot=2`
- `--bias`: per-class score offsets, e.g. `--bias none=0.5`; positive values
  favour a class
- `--blank`: how the CTC blank output is treated (`drop`, default, or `stay`)

## Evaluation

**Setup.** 37,954 held-out stop tokens from the Corpus of Spontaneous Japanese
(CSJ), decoded from the outputs of the published model. The evaluation clips were
prepared with 0.1–0.6 s windows on either side of each stop, wider than the
0.1–0.4 s windows the published model was trained with (see the note under
"Similarities between decoders"). Boundary errors are predicted minus
annotated time, in ms (negative = predicted too early). A boundary is scored
when the token has a predicted stop of the same kind as the annotation (both
non-lenited, or both lenited).

### Coverage and lenition

| | `smooth_legacy` (`--min_frame_length 10`) | `viterbi` |
|---|---|---|
| Tokens with no VOT/lenition prediction | 1,162 (3.1%) | 0 |
| Tokens with a malformed label sequence | 3.8% | 0% |
| Lenition precision / recall / F1 | 0.881 / 0.781 / 0.828 | 0.882 / 0.784 / 0.830 |

### Boundary accuracy

| Boundary | Decoder | Tokens scored | Mean error (bias) | Mean absolute error | Within 5 ms |
|---|---|---|---|---|---|
| Burst (VOT onset) | `smooth_legacy` | 26,513 | −0.05 | 1.82 | 93.6% |
| | `viterbi` | 27,313 | −0.09 | 1.80 | 93.7% |
| Voicing onset (VOT offset) | `smooth_legacy` | 26,513 | +2.44 | 3.36 | 79.0% |
| | `viterbi` | 27,313 | +2.25 | 3.21 | 80.2% |
| Closure onset | `smooth_legacy` | 26,258 | −7.59 | 8.25 | 47.5% |
| | `viterbi` | 27,129 | −7.66 | 8.26 | 47.5% |
| Lenition onset | `smooth_legacy` | 7,519 | −5.05 | 7.38 | 49.0% |
| | `viterbi` | 7,548 | −5.73 | 7.13 | 49.4% |
| Lenition offset | `smooth_legacy` | 7,519 | +4.53 | 6.34 | 51.2% |
| | `viterbi` | 7,548 | +4.37 | 6.24 | 51.8% |

Viterbi decoding scores ~800 more tokens with equal or slightly better accuracy.

### Similarities between decoders

- Burst timing is accurate for both decoders (mean absolute error
  ~1.8 ms; 78.5% within 2 ms with `smooth_legacy`).
- Slight bias in closure duration:
  closures start ~7.6 ms early, voicing onsets are ~2.3 ms late, and lenited
  stretches are ~10 ms too wide. Since the decoder doesn't change this, it comes
  from the model's predictions, not from decoding.
  As a result, predicted closure durations are too long (by 7.6 ms on average
  with `smooth_legacy`).

  **Note (added later):** retraining the same recipe on data prepared with the
  same 0.1–0.6 s windows as these evaluation clips removes most of this bias
  (closure onset bias +0.2 ms, mean absolute error 3.9 ms; see
  [Changes to training since publication](training-changes.md)). The bias
  above therefore most likely reflects the difference between the windows the
  published model was trained with (0.1–0.4 s) and those of the evaluation
  clips, and possibly a benefit of the wider context.
- **Lenition classification** is essentially unchanged (recall 0.78): missed
  lenitions come from the model, not the decoder.

## Other changes in this release

- **Decoder selection:** `--decoder {viterbi, smooth, smooth_legacy}`. Options
  that do not apply to the chosen decoder (e.g. `--min_dur` with
  `--decoder smooth`) are rejected with an error.
- **Logits export:** `--save_logits` writes the model's raw framewise outputs to
  `logits.npz` alongside the predictions; `--logits_only` writes only the
  logits. Saved logits can be decoded later, with any decoder, without
  re-running the model (`scripts/vot_decode.py`).
- **Run records:** every run writes `run_config.json` to the output folder,
  with the command, all resolved options, the decoder's effective settings,
  input and model paths, the code version (git commit), package versions and
  timing.

## Reproducing earlier outputs

```
python -m scripts.vot_predict /path/to/data /path/to/model /path/to/preds --decoder smooth_legacy --min_frame_length N
```

where `N` is the `--min_frame_length` used for the original run (5 if it was
not set).
