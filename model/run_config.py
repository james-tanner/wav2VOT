"""
Run records (run_config.json) for reproducibility.

"""

import json
import os
import platform
import socket
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ["torch", "transformers", "numpy", "pandas", "librosa", "soundfile"]


def _git(*args):
    try:
        out = subprocess.run(["git", "-C", str(REPO_ROOT), *args], capture_output = True, text = True, timeout = 10)
        return out.stdout.rstrip("\n") if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def git_info():
    '''
    Commit, branch and uncommitted-change status of the wav2VOT checkout
    '''
    commit = _git("rev-parse", "HEAD")
    if commit is None:
        return {"commit": None, "note": "not a git checkout, or git not available"}
    status = _git("status", "--porcelain", "--untracked-files=no")
    return {
        "commit": commit,
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "uncommitted_changes": bool(status),
        "changed_files": status.splitlines() if status else [],
    }


def package_versions():
    versions = {"python": platform.python_version()}
    for package in PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def _jsonable(value):
    if isinstance(value, Path):
        return str(value.resolve())
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if hasattr(value, "item"):      ## numpy scalars
        return value.item()
    return value


def _now():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec = "seconds")


class RunRecord:
    '''
    Collects run information and writes it to <out_path>/run_config.json

        record = RunRecord(out_path, "vot_predict", args)
        record.update(decoder = decoder.settings(), inputs = {...})
        record.write()                       ## status "started"
        ...
        record.finish(outputs = {...})       ## status "completed"
    '''

    def __init__(self, out_path, script, args):
        self.path = Path(out_path).joinpath("run_config.json")
        self.record = {
            "script": script,
            "status": "started",
            "started": _now(),
            "finished": None,
            "command": {
                "argv": sys.argv,
                "python": sys.executable,
                "working_directory": str(Path.cwd()),
            },
            "options": _jsonable(vars(args)),
            "code": git_info(),
            "packages": package_versions(),
            "machine": {
                "hostname": socket.gethostname(),
                "platform": platform.platform(),
                ## scheduler job IDs, if running on a cluster
                "job_ids": {k: v for k, v in os.environ.items()
                            if k in ("SLURM_JOB_ID", "SLURM_ARRAY_TASK_ID", "PBS_JOBID", "JOB_ID", "LSB_JOBID")},
            },
        }

    def update(self, **fields):
        self.record.update(_jsonable(fields))

    def write(self):
        self.path.parent.mkdir(parents = True, exist_ok = True)
        with open(self.path, "w") as f:
            json.dump(self.record, f, indent = 2)

    def finish(self, **fields):
        self.update(**fields)
        self.record["status"] = "completed"
        self.record["finished"] = _now()
        self.write()
