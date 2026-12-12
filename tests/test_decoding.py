"""
    Run with python -m tests.test_decoding
"""

import itertools
import numpy as np

from model.decoding import NONE, CLOSURE, VOT, LENITION, ViterbiDecoder, build_decoder, smooth_labels, smooth_legacy
from model.decoding.viterbi import SEGMENT_CLASS

W, C, V, L = NONE, CLOSURE, VOT, LENITION
VALID_SEQUENCES = {(W, V, W), (W, C, V, W), (W, L, W)}
PATHS = [["none_pre", "vot", "none_post"],
         ["none_pre", "closure", "vot", "none_post"],
         ["none_pre", "lenition", "none_post"]]


def peaked_logits(labels, strength = 6.0, noise = 0.5, blank = True, seed = 0):
    '''
    Logits whose framewise argmax is `labels`
    '''
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    logits = rng.normal(0, noise, size = (len(labels), 5 if blank else 4))
    logits[np.arange(len(labels)), labels] += strength
    return logits


def collapse(labels):
    return tuple(k for k, _ in itertools.groupby(labels))


def compositions(total, mins):
    if len(mins) == 1:
        if total >= mins[0]:
            yield (total,)
        return
    for first in range(mins[0], total - sum(mins[1:]) + 1):
        for rest in compositions(total - first, mins[1:]):
            yield (first,) + rest


def brute_force_best(decoder, logits):

    scores = decoder.class_scores(logits)
    best = -np.inf
    for path in PATHS:
        mins = [decoder.min_dur[seg] for seg in path]
        for lengths in compositions(len(logits), mins):
            labels = np.concatenate([[SEGMENT_CLASS[seg]] * n for seg, n in zip(path, lengths)])
            best = max(best, scores[np.arange(len(labels)), labels].sum())
    return best

#############
## Viterbi ##
#############

def test_matches_brute_force():
    rng = np.random.default_rng(1)
    settings = [
        {},
        {"min_dur": {"closure": 2, "vot": 2, "none": 2}},
        {"min_dur": {"lenition": 3}, "bias": {"none": 0.7, "lenition": -0.4}},
        {"blank": "stay"},
        {"blank": "stay", "min_dur": {"vot": 2}, "bias": {"closure": 0.3}},
    ]
    for options in settings:
        decoder = ViterbiDecoder(**options)
        for _ in range(40):
            T = int(rng.integers(3, 10))
            logits = rng.normal(0, 2, size = (T, 5))
            if not np.isfinite(brute_force_best(decoder, logits)):
                continue
            (labels,), (score,) = decoder.decode_batch([logits], return_scores = True)
            assert np.isclose(score, brute_force_best(decoder, logits)), options
            assert np.isclose(score, decoder.path_score(logits, labels)), options


def test_output_always_valid():
    rng = np.random.default_rng(2)
    decoder = ViterbiDecoder(min_dur = {"closure": 3, "vot": 2})
    logits = [rng.normal(0, 3, size = (int(rng.integers(12, 80)), 5)) for _ in range(300)]
    for labels in decoder.decode_batch(logits):
        assert collapse(labels) in VALID_SEQUENCES
        assert labels[0] == W and labels[-1] == W


def test_matches_argmax_when_argmax_is_valid():
    for target in ([W] * 5 + [C] * 8 + [V] * 6 + [W] * 4,
                   [W] * 3 + [V] * 9 + [W] * 7,
                   [W] * 4 + [L] * 12 + [W] * 3):
        labels = ViterbiDecoder().decode(peaked_logits(target))
        assert np.array_equal(labels, target)


def test_flicker_resolved():
    target = [W, W, C, C, V, C, V, V, W, W]
    labels = ViterbiDecoder().decode(peaked_logits(target, strength = 2.0))
    assert collapse(labels) in VALID_SEQUENCES
    assert collapse(labels) == (W, C, V, W)


def test_missing_segment_gets_a_stop():
    ## argmax never leaves "none": decoder must still output one stop
    labels = ViterbiDecoder().decode(peaked_logits([W] * 30))
    assert collapse(labels) in VALID_SEQUENCES


def test_min_duration_enforced():
    target = [W] * 5 + [C] * 6 + [V] * 2 + [W] * 6
    labels = ViterbiDecoder(min_dur = {"vot": 4}).decode(peaked_logits(target))
    assert collapse(labels) == (W, C, V, W)
    assert (labels == V).sum() >= 4


def test_batch_matches_single():
    rng = np.random.default_rng(3)
    decoder = ViterbiDecoder(min_dur = {"closure": 2, "none": 2}, bias = {"vot": 0.2})
    logits = [rng.normal(0, 2, size = (int(rng.integers(6, 50)), 5)) for _ in range(60)]
    batched = decoder.decode_batch(logits, chunk_size = 7)
    for l, b in zip(logits, batched):
        assert np.array_equal(decoder.decode(l), b)


def test_lenition_bias_switches_path():
    ## middle frames equally likely to be VOT or lenition
    T = 20
    logits = np.full((T, 5), -4.0)
    logits[:5, W] = logits[15:, W] = 4.0
    logits[5:15, V] = logits[5:15, L] = 4.0
    assert collapse(ViterbiDecoder(bias = {"lenition": 0.1}).decode(logits)) == (W, L, W)
    assert collapse(ViterbiDecoder(bias = {"lenition": -0.1}).decode(logits)) == (W, V, W)


def test_blank_stay_bridges_blank_frames():
    target = [W] * 5 + [C] * 6 + [V] * 3 + [4] * 2 + [V] * 3 + [W] * 5
    labels = ViterbiDecoder(blank = "stay").decode(peaked_logits(target))
    assert collapse(labels) == (W, C, V, W)
    assert (labels == V).sum() == 8


def test_four_column_logits():
    target = [W] * 4 + [C] * 5 + [V] * 5 + [W] * 4
    labels = ViterbiDecoder().decode(peaked_logits(target, blank = False))
    assert np.array_equal(labels, target)


def test_fallback_for_short_tokens():
    decoder = ViterbiDecoder(min_dur = {"closure": 10, "vot": 10, "lenition": 10, "none": 5})
    labels = decoder.decode(peaked_logits([W, W, V, V, W, W]))
    assert collapse(labels) in VALID_SEQUENCES
    assert decoder.n_fallback == 1

###############
## Smoothing ##
###############

def test_smoothing_keeps_vot_split_by_blank():
    ## a 7-frame VOT with one blank frame: the original smooth_preds deletes it
    preds = [W] * 20 + [V] * 3 + [4] + [V] * 3 + [W] * 20
    out = smooth_labels(preds, min_frame_length = 5)
    assert (out == V).sum() == 7


def test_smoothing_removes_short_segments():
    preds = [W] * 10 + [C] * 2 + [W] * 10
    out = smooth_labels(preds, min_frame_length = 5)
    assert (out == W).all()


def test_legacy_matches_fixed_without_blanks():
    ## the two smoothings only differ when blank frames are present
    rng = np.random.default_rng(4)
    for _ in range(200):
        preds = np.repeat(rng.integers(0, 4, size = 12), rng.integers(1, 9, size = 12))
        assert np.array_equal(smooth_legacy(preds, 5), smooth_labels(preds, 5))


def test_legacy_keeps_original_behaviour():
    ## documents the original behaviour: a blank inside a short VOT deletes it
    preds = [W] * 20 + [V] * 3 + [4] + [V] * 3 + [W] * 20
    assert (smooth_legacy(preds, min_frame_length = 5) == V).sum() == 0

#############
## Options ##
#############

def test_build_decoder_options():
    assert isinstance(build_decoder(), ViterbiDecoder)
    d = build_decoder("viterbi", min_dur = "closure=5,vot=2", bias = "none=0.5", blank = "stay")
    assert d.min_dur["closure"] == 5 and d.min_dur["vot"] == 2 and d.bias[NONE] == 0.5 and d.blank == "stay"
    assert build_decoder("smooth").min_frame_length == 5
    assert build_decoder("smooth_legacy", min_frame_length = 10).smooth is smooth_legacy


def test_build_decoder_rejects_mismatched_options():
    for name, options in (("smooth_legacy", {"min_dur": "10"}),
                          ("smooth", {"bias": "none=1"}),
                          ("smooth", {"blank": "stay"}),
                          ("viterbi", {"min_frame_length": 10}),
                          ("viterbi", {"min_dur": "10"}),
                          ("viterbi", {"min_dur": "vowel=3"})):
        try:
            build_decoder(name, **options)
        except ValueError:
            continue
        raise AssertionError(f"{name} accepted {options}")


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_") and callable(fn)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
