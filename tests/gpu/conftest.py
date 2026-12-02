"""GPU test session setup."""

import pytest
import torch


@pytest.fixture(autouse=True, scope="session")
def _cudnn_sdp_only_when_it_works():
    """SDPA picks cuDNN where it exists; on machines whose cuDNN sublibraries
    fail to load (CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED) it is disabled, as
    benchmarks/backend_compare.py's startup probe does, so SDPA takes flash or
    memory-efficient attention."""
    if torch.cuda.is_available():
        from torch.nn.attention import SDPBackend, sdpa_kernel

        try:
            query = torch.randn(1, 4, 16, 64, device="cuda", dtype=torch.bfloat16)
            with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                torch.nn.functional.scaled_dot_product_attention(query, query, query)
            torch.cuda.synchronize()
        except Exception:  # noqa: BLE001 - any failure means cuDNN SDPA is unusable
            torch.backends.cuda.enable_cudnn_sdp(False)
    yield
