"""Strict device selection and a device record for every result file.

The thesis once ran silently on a CPU-only torch build: qwarm.utils.device.resolve_device("auto")
falls back to CPU without a word. Here the device must be named explicitly, and asking for CUDA
on a machine or build that cannot provide it is an error, never a fallback.
"""
from __future__ import annotations

import subprocess

import torch


def require_device(name: str) -> torch.device:
    """Return torch.device(name), refusing "auto" and refusing CUDA that is not really there."""
    if name == "auto":
        raise ValueError('device must be explicit ("cuda" or "cpu"); "auto" can fall back silently')
    dev = torch.device(name)
    if dev.type == "cuda":
        if torch.version.cuda is None:
            raise RuntimeError(f"torch {torch.__version__} is a CPU-only build; CUDA was requested")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")
        major, minor = torch.cuda.get_device_capability(dev)
        arch = f"sm_{major}{minor}"
        if arch not in torch.cuda.get_arch_list():
            raise RuntimeError(f"this torch build has no kernels for {arch}: {torch.cuda.get_arch_list()}")
    return dev


def _driver_version() -> str | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True, stderr=subprocess.DEVNULL, timeout=20)
        return out.strip().splitlines()[0]
    except Exception:
        return None


def device_record(dev: torch.device) -> dict:
    """What actually ran: written into every result file."""
    rec = {"device": str(dev), "torch": torch.__version__, "torch_cuda_build": torch.version.cuda}
    if dev.type == "cuda":
        major, minor = torch.cuda.get_device_capability(dev)
        rec.update({
            "device_name": torch.cuda.get_device_name(dev),
            "compute_capability": f"{major}.{minor}",
            "arch_list": torch.cuda.get_arch_list(),
            "cudnn": torch.backends.cudnn.version(),
            "driver": _driver_version(),
        })
    else:
        import platform
        rec["device_name"] = f"cpu ({platform.processor()})"
    return rec
