"""
   Run with python -m tests.test_run_config
"""

import json
import shutil
import tempfile
from argparse import Namespace
from pathlib import Path

import numpy as np

from model.decoding import build_decoder
from model.run_config import RunRecord


def test_record_lifecycle():
    out = Path(tempfile.mkdtemp()) / "run"
    try:
        args = Namespace(data_path = Path("index.csv"), out_path = out, decoder = None, min_dur = "vot=2", save_logits = True)
        decoder = build_decoder("viterbi", min_dur = "vot=2")

        record = RunRecord(out, "vot_predict", args)
        record.update(decoder = decoder.settings(), inputs = {"n_tokens": np.int64(3)})
        record.write()
        started = json.loads(out.joinpath("run_config.json").read_text())
        assert started["status"] == "started" and started["finished"] is None

        record.finish(outputs = {"predictions": out / "predictions.csv", "plots": None})
        done = json.loads(out.joinpath("run_config.json").read_text())
        assert done["status"] == "completed" and done["finished"] is not None
        assert done["options"]["data_path"] == str(Path("index.csv").resolve())
        assert done["options"]["min_dur"] == "vot=2" and done["options"]["decoder"] is None
        assert done["decoder"]["decoder"] == "viterbi" and done["decoder"]["min_dur"]["vot"] == 2
        assert done["inputs"]["n_tokens"] == 3
        assert done["outputs"]["plots"] is None
        for key in ("command", "code", "packages", "machine"):
            assert key in done
    finally:
        shutil.rmtree(out.parent)


def test_decoder_settings():
    assert build_decoder("smooth_legacy", min_frame_length = 10).settings() == \
        {"decoder": "smooth_legacy", "min_frame_length": 10}
    settings = build_decoder("viterbi", bias = "none=0.5", blank = "stay").settings()
    assert settings["bias"]["none"] == 0.5 and settings["blank"] == "stay" and settings["min_dur"]["closure"] == 1


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_") and callable(fn)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
