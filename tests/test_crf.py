"""
   Run with python -m tests.test_crf
"""

import itertools

import numpy as np
import torch

from model.crf import GrammarCRFLoss, is_valid_labelling
from model.decoding import NONE, CLOSURE, VOT, LENITION, ViterbiDecoder

W, C, V, L = NONE, CLOSURE, VOT, LENITION
PATHS = [[W, V, W], [W, C, V, W], [W, L, W]]


def valid_labellings(T):
    '''
    Every grammar-valid labelling of T frames
    '''
    out = []
    for path in PATHS:
        for cuts in itertools.combinations(range(1, T), len(path) - 1):
            bounds = (0,) + cuts + (T,)
            out.append(np.concatenate([[c] * (b - a) for c, a, b in zip(path, bounds[:-1], bounds[1:])]))
    return out


def brute_force_log_z(logits):
    scores = [logits[np.arange(len(y)), y].sum() for y in valid_labellings(len(logits))]
    return torch.logsumexp(torch.tensor(scores, dtype = torch.float64), 0).item()


def pad_batch(logit_list, label_list):
    T = max(len(l) for l in logit_list)
    logits = torch.zeros(len(logit_list), T, 4, dtype = torch.float64)
    labels = torch.full((len(logit_list), T), -100, dtype = torch.long)
    for i, (lg, lb) in enumerate(zip(logit_list, label_list)):
        logits[i, :len(lg)] = torch.as_tensor(lg)
        labels[i, :len(lb)] = torch.as_tensor(lb)
    return logits, labels


def test_log_partition_matches_brute_force():
    rng = np.random.default_rng(0)
    crf = GrammarCRFLoss()
    lengths = [3, 4, 5, 6, 7, 8, 9]
    logit_list = [rng.normal(0, 2, size = (T, 4)) for T in lengths]
    logits, _ = pad_batch(logit_list, [[0] * T for T in lengths])
    log_z = crf.log_partition(logits, torch.tensor(lengths))
    for i, lg in enumerate(logit_list):
        assert np.isclose(log_z[i].item(), brute_force_log_z(lg)), lengths[i]


def test_loss_value_and_gradients():
    rng = np.random.default_rng(1)
    crf = GrammarCRFLoss(normalise = False)
    gold = [[W, W, C, C, V, W, W], [W, L, L, W], [W, V, V, V, W]]
    logit_list = [rng.normal(0, 1, size = (len(g), 4)) for g in gold]
    logits, labels = pad_batch(logit_list, gold)
    logits.requires_grad_(True)

    loss, n_used = crf(logits, labels)
    assert n_used == 3
    expected = np.mean([brute_force_log_z(lg) - lg[np.arange(len(g)), g].sum() for lg, g in zip(logit_list, gold)])
    assert np.isclose(loss.item(), expected)
    assert loss.item() > 0

    loss.backward()
    grad = logits.grad
    assert torch.isfinite(grad).all()
    ## gradient = (path marginals - gold one-hot) / batch: sums to 0 over classes, 0 on padding
    assert torch.allclose(grad.sum(-1), torch.zeros_like(grad.sum(-1)), atol = 1e-10)
    assert (grad[labels == -100] == 0).all()


def test_gradcheck():
    torch.manual_seed(0)
    crf = GrammarCRFLoss()
    labels = torch.tensor([[W, C, C, V, W], [W, L, W, -100, -100]])
    logits = torch.randn(2, 5, 4, dtype = torch.float64, requires_grad = True)
    assert torch.autograd.gradcheck(lambda x: crf(x, labels)[0], (logits,))


def test_invalid_gold_skipped():
    crf = GrammarCRFLoss()
    labels = torch.tensor([[W, C, W, W],
                           [C, V, W, W],
                           [W, V, V, W]])
    logits = torch.randn(3, 4, 4, requires_grad = True)
    loss, n_used = crf(logits, labels)
    assert n_used == 1 and torch.isfinite(loss)
    loss, n_used = crf(logits[:2], labels[:2])
    assert n_used == 0 and loss.item() == 0.0
    loss.backward()


def test_viterbi_finds_best_raw_score_path():
    ## the decoder (log-softmax scores) picks the best path under raw scores too
    rng = np.random.default_rng(2)
    decoder = ViterbiDecoder()
    for _ in range(50):
        T = int(rng.integers(3, 9))
        logits = rng.normal(0, 2, size = (T, 4))
        best = max(logits[np.arange(T), y].sum() for y in valid_labellings(T))
        path = decoder.decode(logits)
        assert np.isclose(logits[np.arange(T), path].sum(), best)


def test_training_recovers_gold():
    ## free logits trained with the CRF loss alone decode to the gold labelling
    torch.manual_seed(1)
    crf = GrammarCRFLoss()
    gold = torch.tensor([[W] * 4 + [C] * 5 + [V] * 3 + [W] * 4])
    logits = torch.zeros(1, gold.shape[1], 4, requires_grad = True)
    optimiser = torch.optim.Adam([logits], lr = 0.1)
    for _ in range(200):
        optimiser.zero_grad()
        loss, _ = crf(logits, gold)
        loss.backward()
        optimiser.step()
    assert np.array_equal(ViterbiDecoder().decode(logits.detach()[0].numpy()), gold[0].numpy())


def test_is_valid_labelling():
    assert is_valid_labelling([W, C, V, W]) and is_valid_labelling([W, W, V, W]) and is_valid_labelling([W, L, L, W])
    assert not is_valid_labelling([W, C, W]) and not is_valid_labelling([W, V, C, V, W]) and not is_valid_labelling([W, V])


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_") and callable(fn)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
