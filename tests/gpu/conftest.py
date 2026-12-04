"""GPU test session setup."""

import pytest
import torch


@pytest.fixture(autouse=True, scope="session")
def _cudnn_sdp_only_when_it_works():
    """SDPA picks cuDNN where it exists: benchmarks/backend_compare.py's
    startup probe first pins PyTorch's own cuDNN sublibraries (a system cuDNN
    on LD_LIBRARY_PATH otherwise mixes in), and disables cuDNN SDPA only where
    it still fails, so SDPA then takes flash or memory-efficient attention."""
    if torch.cuda.is_available():
        from benchmarks.backend_compare import _probe_cudnn_sdp

        _probe_cudnn_sdp()
    yield
