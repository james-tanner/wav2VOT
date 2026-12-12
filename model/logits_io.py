import json
import numpy as np

def save_logits(path, ids, logits, durations, left_windows, starts, meta = None, fp16 = False):
    lengths = [len(l) for l in logits]
    offsets = np.zeros(len(logits) + 1, dtype = np.int64)
    offsets[1:] = np.cumsum(lengths)
    np.savez(
        path,
        ids = np.array([str(i) for i in ids], dtype = str),
        offsets = offsets,
        logits = np.concatenate(logits, axis = 0).astype(np.float16 if fp16 else np.float32),
        durations = np.asarray(durations, dtype = np.float64),
        left_windows = np.asarray(left_windows, dtype = np.float64),
        starts = np.asarray(starts, dtype = np.float64),
        meta = np.array(json.dumps(meta or {})),
    )


def load_logits(paths):
    if isinstance(paths, (str, bytes)) or not hasattr(paths, "__iter__"):
        paths = [paths]
    tokens = {"ids": [], "logits": [], "durations": [], "left_windows": [], "starts": []}
    metas = []
    for path in paths:
        with np.load(path) as z:
            offsets = z["offsets"]
            logits = z["logits"]
            tokens["ids"] += [str(i) for i in z["ids"]]
            tokens["logits"] += [logits[offsets[i]:offsets[i + 1]] for i in range(len(offsets) - 1)]
            tokens["durations"] += list(z["durations"])
            tokens["left_windows"] += list(z["left_windows"])
            tokens["starts"] += list(z["starts"])
            metas.append(json.loads(str(z["meta"])))
    return tokens, metas
