"""M0 GPU verification: write results/m0/gpu_check.json with the full stack record.

Usage: .venv/Scripts/python.exe scripts/verify_gpu.py
"""
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from dsp import ROOT  # noqa: E402
from dsp.device import require_device  # noqa: E402
from dsp.gpucheck import assert_all_on, run_gpu_check  # noqa: E402
from dsp.stack import stack_record  # noqa: E402


def main() -> None:
    dev = require_device("cuda")
    res = run_gpu_check("cuda", iterations=2, episodes=6, seed=0)
    assert_all_on(res, "cuda")
    out = {"check": "m0_gpu", "passed": True, "stack": stack_record(dev, seeds=[0]), "result": res,
           "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    p = ROOT / "results" / "m0" / "gpu_check.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
