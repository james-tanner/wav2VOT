"""
Grammar-constrained CRF loss for framewise wav2VOT logits.

For each token, the loss is the negative log-probability of the gold frame
labelling among all labellings allowed by the decoding grammar
(model/decoding/viterbi.py):

    none -> VOT -> none
    none -> closure -> VOT -> none
    none -> lenition -> none

    loss = log sum_{valid paths y'} exp(score(y')) - score(gold)
    score(y) = sum_t logits[t, y_t]
"""

from itertools import groupby

import torch
import torch.nn as nn

from model.decoding.labels import NONE, CLOSURE, VOT, LENITION, NUM_CLASSES
from model.decoding.viterbi import ViterbiDecoder

## stands in for -inf: unreachable lattice states would otherwise give NaN gradients
NEG = -1e9

VALID_SEQUENCES = {(NONE, VOT, NONE), (NONE, CLOSURE, VOT, NONE), (NONE, LENITION, NONE)}


def is_valid_labelling(labels):
    '''
    True if a frame labelling collapses to one of the grammar's sequences
    '''
    return tuple(k for k, _ in groupby(labels)) in VALID_SEQUENCES


class GrammarCRFLoss(nn.Module):
    '''
    Parameters
    ----------
    normalise : bool
        Divide each token's loss by its number of frames, so the loss is on a
        per-frame scale comparable to the cross-entropy (default: True).

    forward(logits, labels) -> (loss, n_used)
        logits : (B, T, 4) raw logits
        labels : (B, T) gold frame labels, -100 for padding frames
                 (padding must come after each token's frames)
        loss   : mean over tokens with a valid gold labelling (0 if none)
        n_used : number of such tokens
    '''

    def __init__(self, normalise = True):
        super().__init__()
        self.normalise = normalise
        ## the grammar lattice used by the Viterbi decoder (no minimum durations)
        graph = ViterbiDecoder()
        self.register_buffer("pred_idx", torch.as_tensor(graph.pred_idx), persistent = False)
        self.register_buffer("state_class", torch.as_tensor(graph.state_class), persistent = False)
        self.num_states = graph.num_states
        self.start_state = graph.start_state
        self.end_state = graph.end_state

    def log_partition(self, logits, lengths):
        '''
        log of the summed exp-scores of all valid paths, per token: (B,)
        '''
        B, T, _ = logits.shape
        em = logits[:, :, self.state_class]
        dummy = em.new_full((B, 1), NEG)

        alpha = em.new_full((B, self.num_states), NEG)
        alpha[:, self.start_state] = em[:, 0, self.start_state]
        log_z = torch.where(lengths == 1, alpha[:, self.end_state], em.new_full((B,), NEG))

        for t in range(1, T):
            prev = torch.cat([alpha, dummy], dim = 1)[:, self.pred_idx]
            alpha = torch.logsumexp(prev, dim = -1) + em[:, t]
            log_z = torch.where(lengths - 1 == t, alpha[:, self.end_state], log_z)
        return log_z

    def forward(self, logits, labels):
        if logits.shape[-1] != NUM_CLASSES:
            raise ValueError(f"GrammarCRFLoss expects {NUM_CLASSES}-class logits, got {logits.shape[-1]}")
        ## promote half precision (mixed-precision training); keep float32/float64
        if logits.dtype in (torch.float16, torch.bfloat16):
            logits = logits.float()
        lengths = (labels != -100).sum(dim = 1)

        ## tokens whose gold labelling is a valid path
        use = torch.tensor([bool(n > 0) and is_valid_labelling(l[:n].tolist())
                            for l, n in zip(labels.cpu(), lengths.cpu())], device = logits.device)
        n_used = int(use.sum())
        if n_used == 0:
            return logits.sum() * 0.0, 0

        logits, labels, lengths = logits[use], labels[use], lengths[use]

        ## score of the gold path
        frame_mask = labels != -100
        gold = logits.gather(-1, labels.clamp(min = 0).unsqueeze(-1)).squeeze(-1)
        gold_score = (gold * frame_mask).sum(dim = 1)

        nll = self.log_partition(logits, lengths) - gold_score
        if self.normalise:
            nll = nll / lengths
        return nll.mean(), n_used
