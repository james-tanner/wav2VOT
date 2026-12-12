import numpy as np
from .labels import NONE, CLOSURE, VOT, LENITION, BLANK, NUM_CLASSES

## GRAMMAR ##
## grammar segments, their frame class, and the segments each can be followed by
SEGMENTS = ["none_pre", "closure", "vot", "lenition", "none_post"]
SEGMENT_CLASS = {"none_pre": NONE, "closure": CLOSURE, "vot": VOT, "lenition": LENITION, "none_post": NONE}
SEGMENT_NEXT = {
    "none_pre": ["closure", "vot", "lenition"],
    "closure": ["vot"],
    "vot": ["none_post"],
    "lenition": ["none_post"],
    "none_post": [],
}
SEGMENT_KEYS = {"none": ["none_pre", "none_post"], "closure": ["closure"], "vot": ["vot"], "lenition": ["lenition"]}
CLASS_KEYS = {"none": NONE, "closure": CLOSURE, "vot": VOT, "lenition": LENITION}


## convenience function
def log_softmax(x, axis = -1):
    x = x - x.max(axis = axis, keepdims = True)
    return x - np.log(np.exp(x).sum(axis = axis, keepdims = True))


class ViterbiDecoder:
    '''
    min_dur : dict, optional
        Minimum segment length in frames, keyed by "none", "closure", "vot",
        "lenition" (default 1 for all). "none" applies to both edges.
    bias : dict, optional
        Constant added to a class's log-probability on every frame, keyed as
        min_dur (default 0). Positive values favour that class.
    blank : {"drop", "stay"}
        How to treat the CTC blank column, if the logits have one:
        "drop" renormalises over the 4 real classes; "stay" adds the blank
        probability to every class, so blank frames don't favour any state.
    '''

    def __init__(self, min_dur = None, bias = None, blank = "drop"):
        if blank not in ("drop", "stay"):
            raise ValueError(f"blank must be 'drop' or 'stay', not {blank!r}")
        self.blank = blank

        min_dur = dict(min_dur or {})
        bias = dict(bias or {})
        for d, name in ((min_dur, "min_dur"), (bias, "bias")):
            unknown = set(d) - set(SEGMENT_KEYS)
            if unknown:
                raise ValueError(f"Unknown {name} keys {sorted(unknown)}; use {sorted(SEGMENT_KEYS)}")

        self.min_dur = {seg: 1 for seg in SEGMENTS}
        for key, k in min_dur.items():
            if int(k) < 1:
                raise ValueError(f"min_dur values must be >= 1 (got {key}={k})")
            for seg in SEGMENT_KEYS[key]:
                self.min_dur[seg] = int(k)

        self.bias = np.zeros(NUM_CLASSES)
        for key, b in bias.items():
            self.bias[CLASS_KEYS[key]] = float(b)

        self._build_graph()
        self._fallback = None
        self.n_fallback = 0

    def _build_graph(self):
        index, states = {}, []
        for seg in SEGMENTS:
            for i in range(self.min_dur[seg]):
                index[(seg, i)] = len(states)
                states.append((seg, i))

        preds = [[] for _ in states]
        for seg in SEGMENTS:
            k = self.min_dur[seg]
            for i in range(1, k):
                preds[index[(seg, i)]].append(index[(seg, i - 1)])
            last = index[(seg, k - 1)]
            preds[last].append(last)
            for nxt in SEGMENT_NEXT[seg]:
                preds[index[(nxt, 0)]].append(last)

        self.states = states
        self.num_states = len(states)
        self.state_class = np.array([SEGMENT_CLASS[seg] for seg, _ in states])

        width = max(len(p) for p in preds)
        self.pred_idx = np.full((self.num_states, width), self.num_states, dtype = np.int64)
        for s, p in enumerate(preds):
            self.pred_idx[s, :len(p)] = p

        self.start_state = index[("none_pre", 0)]
        self.end_state = index[("none_post", self.min_dur["none_post"] - 1)]

    def class_scores(self, logits):
        logits = np.asarray(logits, dtype = np.float64)
        if logits.ndim != 2 or logits.shape[1] not in (NUM_CLASSES, NUM_CLASSES + 1):
            raise ValueError(f"Expected (T, 4) or (T, 5) logits, got {logits.shape}")

        if logits.shape[1] == NUM_CLASSES or self.blank == "drop":
            scores = log_softmax(logits[:, :NUM_CLASSES])
        else:
            lp = log_softmax(logits)
            scores = np.logaddexp(lp[:, :NUM_CLASSES], lp[:, [BLANK]])
        return scores + self.bias

    def path_score(self, logits, labels):
        scores = self.class_scores(logits)
        return float(scores[np.arange(len(labels)), labels].sum())

    def settings(self):
        return {
            "decoder": "viterbi",
            "min_dur": {"none": self.min_dur["none_pre"], "closure": self.min_dur["closure"],
                        "vot": self.min_dur["vot"], "lenition": self.min_dur["lenition"]},
            "bias": {key: float(self.bias[c]) for key, c in CLASS_KEYS.items()},
            "blank": self.blank,
            "n_fallback": int(self.n_fallback),
        }

    def decode(self, logits):
        return self.decode_batch([logits])[0]

    def __call__(self, logits):
        return self.decode(logits)

    def decode_batch(self, logits_list, chunk_size = 1024, return_scores = False):
        lengths = np.array([len(l) for l in logits_list])
        order = np.argsort(lengths, kind = "stable")
        labels = [None] * len(logits_list)
        scores = np.full(len(logits_list), -np.inf)

        for c in range(0, len(order), chunk_size):
            idx = order[c:c + chunk_size]
            chunk_labels, chunk_scores = self._decode_chunk([logits_list[i] for i in idx])
            for j, i in enumerate(idx):
                labels[i] = chunk_labels[j]
                scores[i] = chunk_scores[j]

        ## tokens too short to fit the minimum durations: decode without them
        infeasible = np.where(~np.isfinite(scores))[0]
        if len(infeasible):
            if all(k == 1 for k in self.min_dur.values()):
                raise ValueError(f"{len(infeasible)} tokens are too short (< 3 frames) for any valid path")
            if self._fallback is None:
                self._fallback = ViterbiDecoder(bias = {k: self.bias[v] for k, v in CLASS_KEYS.items()}, blank = self.blank)
            fb_labels, fb_scores = self._fallback.decode_batch([logits_list[i] for i in infeasible], return_scores = True)
            for j, i in enumerate(infeasible):
                labels[i] = fb_labels[j]
                scores[i] = fb_scores[j]
            self.n_fallback += len(infeasible)

        return (labels, scores) if return_scores else labels

    def _decode_chunk(self, chunk):
        n = len(chunk)
        lengths = np.array([len(l) for l in chunk])
        t_max = lengths.max()
        if lengths.min() < 1:
            raise ValueError("Cannot decode an empty token")

        ## per-class scores, zero-padded beyond each token's end
        em = np.zeros((n, t_max, NUM_CLASSES))
        for i, logits in enumerate(chunk):
            em[i, :lengths[i]] = self.class_scores(logits)

        S = self.num_states
        cls = self.state_class
        delta = np.full((n, S + 1), -np.inf)
        delta[:, self.start_state] = em[:, 0, cls[self.start_state]]
        back = np.zeros((t_max, n, S), dtype = np.int32)
        final = np.full(n, -np.inf)

        ends = lengths == 1
        final[ends] = delta[ends, self.end_state]
        state_range = np.arange(S)[None, :]

        for t in range(1, t_max):
            cand = delta[:, self.pred_idx]
            best = cand.argmax(axis = -1)
            back[t] = self.pred_idx[state_range, best]
            delta[:, :S] = np.take_along_axis(cand, best[..., None], axis = -1)[..., 0] + em[:, t, cls]
            ends = lengths - 1 == t
            final[ends] = delta[ends, self.end_state]

        ## trace back from each token's own last frame
        labels = np.zeros((n, t_max), dtype = np.int64)
        cur = np.full(n, self.end_state)
        rows = np.arange(n)
        for t in range(t_max - 1, -1, -1):
            active = t < lengths
            labels[active, t] = cls[cur[active]]
            if t > 0:
                cur[active] = back[t, rows[active], cur[active]]

        return [labels[i, :lengths[i]] for i in range(n)], final
