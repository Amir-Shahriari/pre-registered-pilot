"""Execution-stack record written into every result file: git commit, packages, device, seeds."""
from __future__ import annotations

import hashlib
import pathlib
import platform
import subprocess

from dsp import ROOT
from dsp.device import device_record

CODE_PATHS = ("dsp", "src", "vendor", "scripts", "tests", "prereg", "configs", "data",
              "conftest.py", "pyproject.toml", "requirements-lock.txt")


def _git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True,
                                   stderr=subprocess.DEVNULL).strip()


def git_commit() -> str | None:
    try:
        return _git("rev-parse", "HEAD")
    except subprocess.CalledProcessError:
        return None          # no commit yet


def git_dirty() -> bool:
    """True if a tracked file differs from HEAD or an untracked file sits under a code path."""
    if _git("status", "--porcelain", "--untracked-files=no"):
        return True
    present = [p for p in CODE_PATHS if (ROOT / p).exists()]
    return bool(present and _git("status", "--porcelain", "--untracked-files=all", "--", *present))


def sha256_file(path: str | pathlib.Path) -> str:
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def stack_record(dev, seeds=None) -> dict:
    import networkx
    import numpy
    import scipy
    import torch
    import torch_geometric

    import qwarm
    qwarm_file = pathlib.Path(qwarm.__file__).resolve()
    if ROOT.resolve() not in qwarm_file.parents:
        raise RuntimeError(f"qwarm imported from {qwarm_file}, not the vendored copy")
    return {
        "git_commit": git_commit(),
        "git_dirty": git_dirty(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {"torch": torch.__version__, "torch_geometric": torch_geometric.__version__,
                     "numpy": numpy.__version__, "scipy": scipy.__version__,
                     "networkx": networkx.__version__},
        "env_lock_sha256": sha256_file(ROOT / "requirements-lock.txt"),
        "qwarm_source": str(qwarm_file.parent.relative_to(ROOT.resolve())),
        **device_record(dev),
        "seeds": seeds,
    }


# BLAS/OpenMP pools read these when numpy/torch load, so they are set before a worker imports either.
THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def thread_record() -> dict:
    """This process's CPU thread settings (recorded per unit by the worker that ran it)."""
    import os

    import torch
    return {"torch_threads": torch.get_num_threads(),
            "torch_interop_threads": torch.get_num_interop_threads(),
            "thread_env": {k: os.environ.get(k) for k in THREAD_ENV}}


def limit_threads(n: int) -> dict:
    """Pin this process to n CPU threads (torch intra- and inter-op, OpenMP/BLAS)."""
    import os
    for k in THREAD_ENV:
        os.environ[k] = str(n)
    import torch
    torch.set_num_threads(n)
    if torch.get_num_interop_threads() != n:
        torch.set_num_interop_threads(n)
    rec = thread_record()
    if rec["torch_threads"] != n or rec["torch_interop_threads"] != n:
        raise RuntimeError(f"could not pin torch to {n} thread(s): {rec}")
    return rec
