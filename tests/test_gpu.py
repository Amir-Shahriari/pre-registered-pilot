"""The model and the replay-batch computation run on CUDA, and the device can never fall back silently."""
import pytest
import torch

from dsp.device import device_record, require_device
from dsp.gpucheck import assert_all_on, run_gpu_check


def test_auto_device_is_refused():
    with pytest.raises(ValueError):
        require_device("auto")


@pytest.mark.gpu
def test_torch_build_supports_this_gpu():
    dev = require_device("cuda")              # raises on a CPU-only build or a missing sm_XY kernel
    rec = device_record(dev)
    assert rec["torch_cuda_build"] is not None
    major, minor = torch.cuda.get_device_capability(dev)
    assert f"sm_{major}{minor}" in rec["arch_list"]


@pytest.mark.gpu
def test_training_and_replay_batches_run_on_cuda():
    res = run_gpu_check("cuda", iterations=2, episodes=4)
    assert_all_on(res, "cuda")
    assert res["peak_cuda_mem_mb"] > 0
