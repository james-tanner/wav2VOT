"""
Tests for choosing the train/eval sets in scripts/vot_train.py. Run from the
repo root with either

    python -m pytest tests/test_vot_train.py
    python -m tests.test_vot_train
"""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from scripts.vot_train import get_train_eval, lenition_summary, lenition_problems, check_lenition

REPO_ROOT = Path(__file__).resolve().parents[1]


def make_dataset(n = 100, speaker = "A01F"):
    '''
    A temporary prepared-dataset folder: data.csv plus an (empty) wavs/ folder
    '''
    folder = Path(tempfile.mkdtemp())
    folder.joinpath("wavs").mkdir()
    data = pd.DataFrame({
        "obs_id": [f"{speaker}{i:04d}_00{i:08d}L" for i in range(n)],
        "closure_start": 0.03,
        "vot_start": np.linspace(0.06, 0.08, n),
        "vot_end": np.linspace(0.07, 0.11, n),
        "lenition": [i % 4 == 0 for i in range(n)],
    })
    data.to_csv(folder.joinpath("data.csv"), index = False)
    return folder


def read_ids(path):
    return pd.read_csv(path, dtype = {"obs_id": str})["obs_id"]


def assert_raises(fn, message):
    try:
        fn()
    except ValueError as e:
        assert message in str(e), f"expected {message!r} in {str(e)!r}"
        return
    raise AssertionError(f"no ValueError raised (expected {message!r})")

################
## SPLIT MODE ##
################

def test_split_matches_previous_behaviour():
    ## the default split must reproduce the split earlier models were trained on
    folder = make_dataset()
    try:
        train, eval_ = get_train_eval(folder)
        assert train == folder / "train.csv" and eval_ == folder / "eval.csv"
        expected_train, expected_eval = train_test_split(pd.read_csv(folder / "data.csv"), test_size = 0.2, random_state = 42)
        assert pd.read_csv(train).equals(expected_train.reset_index(drop = True))
        assert pd.read_csv(eval_).equals(expected_eval.reset_index(drop = True))
    finally:
        shutil.rmtree(folder)


def test_split_partitions_the_data():
    folder = make_dataset()
    try:
        train, eval_ = get_train_eval(folder)
        train_ids, eval_ids, all_ids = set(read_ids(train)), set(read_ids(eval_)), set(read_ids(folder / "data.csv"))
        assert not train_ids & eval_ids
        assert train_ids | eval_ids == all_ids
        assert (len(train_ids), len(eval_ids)) == (80, 20)
    finally:
        shutil.rmtree(folder)


def test_split_is_deterministic():
    folder = make_dataset()
    try:
        first = read_ids(get_train_eval(folder)[1]).tolist()
        second = read_ids(get_train_eval(folder)[1]).tolist()
        assert first == second
    finally:
        shutil.rmtree(folder)


def test_split_accepts_csv_path_and_test_size():
    folder = make_dataset()
    try:
        train, eval_ = get_train_eval(folder / "data.csv", test_size = 0.3)
        assert train.parent == folder and eval_.parent == folder
        assert (len(read_ids(train)), len(read_ids(eval_))) == (70, 30)
    finally:
        shutil.rmtree(folder)

################
## TRAIN/EVAL ##
################

def test_given_sets_used_as_is():
    folder = make_dataset()
    try:
        data = pd.read_csv(folder / "data.csv", dtype = {"obs_id": str})
        data.iloc[:60].to_csv(folder / "my_train.csv", index = False)
        data.iloc[60:].to_csv(folder / "my_eval.csv", index = False)
        before = {p.name: p.stat().st_mtime_ns for p in folder.iterdir()}

        train, eval_ = get_train_eval(folder / "my_train.csv", folder / "my_eval.csv")

        assert train == folder / "my_train.csv" and eval_ == folder / "my_eval.csv"
        ## nothing written or changed: no train.csv / eval.csv created
        assert before == {p.name: p.stat().st_mtime_ns for p in folder.iterdir()}
    finally:
        shutil.rmtree(folder)


def test_given_sets_in_different_folders():
    ## each CSV only needs its own wavs/ folder
    train_folder, eval_folder = make_dataset(speaker = "A01F"), make_dataset(n = 30, speaker = "S02M")
    try:
        train, eval_ = get_train_eval(train_folder / "data.csv", eval_folder / "data.csv")
        assert train == train_folder / "data.csv" and eval_ == eval_folder / "data.csv"
    finally:
        shutil.rmtree(train_folder)
        shutil.rmtree(eval_folder)


def test_test_size_rejected_with_eval_csv():
    folder = make_dataset()
    try:
        get_train_eval(folder)
        assert_raises(lambda: get_train_eval(folder / "train.csv", folder / "eval.csv", test_size = 0.2),
                      "--test_size has no effect")
    finally:
        shutil.rmtree(folder)


def test_missing_csv_rejected():
    folder = make_dataset()
    try:
        get_train_eval(folder)
        assert_raises(lambda: get_train_eval(folder / "train.csv", folder / "missing.csv"), "does not exist")
        assert_raises(lambda: get_train_eval(folder / "missing.csv", folder / "eval.csv"), "does not exist")
    finally:
        shutil.rmtree(folder)


def test_missing_wavs_folder_rejected():
    folder, elsewhere = make_dataset(), Path(tempfile.mkdtemp())
    try:
        get_train_eval(folder)
        shutil.copy(folder / "eval.csv", elsewhere / "eval.csv")
        assert_raises(lambda: get_train_eval(folder / "train.csv", elsewhere / "eval.csv"), "No wavs/ folder")
    finally:
        shutil.rmtree(folder)
        shutil.rmtree(elsewhere)


def test_overlapping_sets_rejected():
    folder = make_dataset()
    try:
        get_train_eval(folder)
        leaky = pd.concat([pd.read_csv(folder / "eval.csv"), pd.read_csv(folder / "train.csv").head(3)])
        leaky.to_csv(folder / "eval_leaky.csv", index = False)
        assert_raises(lambda: get_train_eval(folder / "train.csv", folder / "eval_leaky.csv"),
                      "3 tokens are in both")
    finally:
        shutil.rmtree(folder)

##################
## CHECK ERRORS ##
##################

def test_cli_reports_errors_before_training():
    ## option errors stop the script (exit code 2) before any model is built
    folder = make_dataset()
    try:
        get_train_eval(folder)
        result = subprocess.run(
            [sys.executable, "-m", "scripts.vot_train", str(folder / "train.csv"), str(folder / "checkpoints"),
             "--eval_csv", str(folder / "eval.csv"), "--test_size", "0.2", "--use_cpu"],
            cwd = REPO_ROOT, capture_output = True, text = True, timeout = 300)
        assert result.returncode == 2, result.stderr[-2000:]
        assert "--test_size has no effect" in result.stderr
        assert not (folder / "checkpoints").exists()
    finally:
        shutil.rmtree(folder)


####################
## LENITION CHECK ##
####################

def write_csv(folder, name, **columns):
    n = len(next(iter(columns.values())))
    pd.DataFrame({"obs_id": [f"A01F{i:04d}_x" for i in range(n)], **columns}).to_csv(folder / name, index = False)
    return folder / name


def test_lenition_counts():
    folder = Path(tempfile.mkdtemp())
    try:
        path = write_csv(folder, "train.csv", lenition = [1, 1, 0, 0, 0, None, 2])
        summary = lenition_summary(path)
        assert (summary["lenited"], summary["plain"], summary["missing"], summary["other"]) == (2, 3, 1, 1)
        assert summary["other_examples"] == [2]
        ## one text value makes pandas read the whole column as text, so "1" no longer
        ## equals 1 and training (model/data.py) treats every token as plain: the counts must say so
        summary = lenition_summary(write_csv(folder, "text.csv", lenition = [1, 0, 0, "yes"]))
        assert (summary["lenited"], summary["plain"], summary["other"]) == (0, 0, 4)
        ## booleans written by pandas count like 1/0, as in model/data.py
        summary = lenition_summary(write_csv(folder, "bool.csv", lenition = [True, False, False]))
        assert (summary["lenited"], summary["plain"], summary["other"]) == (1, 2, 0)
    finally:
        shutil.rmtree(folder)


def test_lenition_problems():
    folder = Path(tempfile.mkdtemp())
    try:
        assert lenition_problems(lenition_summary(write_csv(folder, "ok.csv", lenition = [1, 0, 0]))) == []

        misnamed = lenition_problems(lenition_summary(write_csv(folder, "misnamed.csv", lenit = [1, 0, 0])))
        assert len(misnamed) == 1 and "no 'lenition' column" in misnamed[0] and "lenit" in misnamed[0]

        plain_only = lenition_problems(lenition_summary(write_csv(folder, "plain.csv", lenition = [0, 0, 0])))
        assert plain_only == ["all labelled tokens are plain"]
        lenited_only = lenition_problems(lenition_summary(write_csv(folder, "lenited.csv", lenition = [1, 1])))
        assert lenited_only == ["all labelled tokens are lenited"]

        other = lenition_problems(lenition_summary(write_csv(folder, "other.csv", lenition = [1, 0, 0, 2])))
        assert len(other) == 1 and "other than 0/1" in other[0]

        ## a text value turns the whole column into text: nothing counts as lenited
        text = lenition_problems(lenition_summary(write_csv(folder, "text.csv", lenition = [1, 0, "L"])))
        assert len(text) == 2 and "other than 0/1" in text[0] and text[1] == "all labelled tokens are plain"
    finally:
        shutil.rmtree(folder)


def test_check_lenition_decisions():
    folder = Path(tempfile.mkdtemp())
    try:
        good = write_csv(folder, "good.csv", lenition = [1, 0, 0, 1])
        bad = write_csv(folder, "bad.csv", lenit = [1, 0, 0, 1])
        ## no problems: continue without asking (input would raise if called)
        assert check_lenition(good, good, interactive = True)
        ## eval-set problems only warn
        assert check_lenition(good, bad, interactive = False)
        ## training-set problems: stop when nobody can answer, unless ignored
        assert not check_lenition(bad, good, interactive = False)
        assert check_lenition(bad, good, ignore = True, interactive = False)
        ## at a terminal, the answer decides
        import builtins
        original = builtins.input
        try:
            for answer, expected in (("y", True), ("yes", True), ("n", False), ("", False)):
                builtins.input = lambda prompt, a = answer: a
                assert check_lenition(bad, good, interactive = True) == expected, answer
        finally:
            builtins.input = original
    finally:
        shutil.rmtree(folder)


def test_cli_stops_on_lenition_problem_before_cleaning():
    ## a batch run (no terminal) stops at the check, and --clean has not deleted anything yet
    folder = make_dataset()
    try:
        data = pd.read_csv(folder / "data.csv").rename(columns = {"lenition": "lenit"})
        data.to_csv(folder / "data.csv", index = False)
        (folder / "checkpoints").mkdir()
        (folder / "checkpoints" / "keep.txt").write_text("previous run")
        result = subprocess.run(
            [sys.executable, "-m", "scripts.vot_train", str(folder), str(folder / "checkpoints"), "--clean", "--use_cpu"],
            cwd = REPO_ROOT, capture_output = True, text = True, timeout = 300, stdin = subprocess.DEVNULL)
        assert result.returncode == 1, result.stdout[-2000:] + result.stderr[-2000:]
        assert "no 'lenition' column" in result.stdout and "lenit" in result.stdout
        assert "--ignore_lenition_check" in result.stdout
        assert (folder / "checkpoints" / "keep.txt").exists()
    finally:
        shutil.rmtree(folder)


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_") and callable(fn)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")