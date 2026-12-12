"""
   Run with python -m tests.test_logits_io
"""

import numpy as np
from model.logits_io import save_logits, load_logits

def make_tokens(seed = 0, lengths = (120, 95, 203)):
    rng = np.random.default_rng(seed)
    return [rng.normal(size = (T, 5)).astype(np.float32) for T in lengths]


def test_round_trip(tmp_path = None):
    path = (tmp_path or __import__("pathlib").Path(".")) / "test_logits.npz"
    logits = make_tokens()
    save_logits(path, ["a", "b", "c"], logits, [0.12, 0.095, 0.203], [0.03, 0.04, 0.05], [1.0, 2.0, 3.0],
                meta = {"model_path": "m"})
    tokens, metas = load_logits(path)
    assert tokens["ids"] == ["a", "b", "c"]
    assert all(np.array_equal(x, y) for x, y in zip(logits, tokens["logits"]))
    assert tokens["durations"] == [0.12, 0.095, 0.203]
    assert tokens["left_windows"] == [0.03, 0.04, 0.05] and tokens["starts"] == [1.0, 2.0, 3.0]
    assert metas == [{"model_path": "m"}]
    if tmp_path is None:
        path.unlink()


def test_multiple_files(tmp_path = None):
    base = tmp_path or __import__("pathlib").Path(".")
    paths = [base / "test_shard0.npz", base / "test_shard1.npz"]
    for i, path in enumerate(paths):
        save_logits(path, [f"s{i}a", f"s{i}b"], make_tokens(i, (50, 60)), [0.05, 0.06], [0.0] * 2, [0.0] * 2)
    tokens, metas = load_logits(paths)
    assert tokens["ids"] == ["s0a", "s0b", "s1a", "s1b"] and len(metas) == 2
    if tmp_path is None:
        for path in paths:
            path.unlink()


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_") and callable(fn)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
