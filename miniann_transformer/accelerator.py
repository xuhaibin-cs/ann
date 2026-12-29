"""Optional GPU matrix multiplication behind a NumPy interface.

NumPy in float64 is the reference. A GPU product runs in float32 and pays for
two copies, so it only helps for large matrices. Set RESEARCH_DEVICE to:

    auto  use the GPU only where it is faster (default)
    cpu   never use the GPU
    mps   use the GPU for all but tiny products, to compare float32 with float64
"""

from __future__ import annotations

import os
import subprocess
from contextlib import contextmanager
from functools import lru_cache
from typing import Any, Iterator

import numpy as np

# Scalar multiplications above which the GPU wins, copies included
# (roughly 800 x 800 matrices on an M5 Max).
AUTO_GPU_WORK = 2**29
FORCED_GPU_MIN_SIZE = 128

_cpu_only_depth = 0


def _requested_device() -> str:
    return os.environ.get("RESEARCH_DEVICE", "auto").lower()


def _apple_chip_name() -> str:
    try:
        result = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            check=True,
            timeout=2,
        )
        return result.stdout.strip() or "Apple GPU"
    except (OSError, subprocess.SubprocessError):
        return "Apple GPU"


@lru_cache(maxsize=1)
def accelerator_info() -> dict[str, Any]:
    cpu = {"backend": "numpy", "device": "cpu", "accelerated": False}
    if _requested_device() == "cpu":
        return cpu
    try:
        import torch
    except ImportError:
        return cpu
    if torch.backends.mps.is_available():
        device, name = "mps", _apple_chip_name()
    elif torch.cuda.is_available():
        device, name = "cuda", torch.cuda.get_device_name(0)
    else:
        return cpu
    return {
        "backend": "torch",
        "device": device,
        "accelerated": True,
        "deviceName": name,
        "dtype": "float32",
    }


@contextmanager
def cpu_only() -> Iterator[None]:
    """Keep every product in float64, as gradient checking requires."""
    global _cpu_only_depth
    _cpu_only_depth += 1
    try:
        yield
    finally:
        _cpu_only_depth -= 1


def uses_gpu(left: np.ndarray, right: np.ndarray) -> bool:
    requested = _requested_device()
    if _cpu_only_depth or requested == "cpu":
        return False
    if requested == "auto":
        columns = right.shape[-1] if right.ndim > 1 else 1
        worthwhile = left.size * columns >= AUTO_GPU_WORK
    else:
        worthwhile = left.size + right.size >= FORCED_GPU_MIN_SIZE
    return worthwhile and accelerator_info()["accelerated"]


def matmul(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Return left @ right, computed on the GPU only when `uses_gpu` says so."""
    if not uses_gpu(left, right):
        return np.matmul(left, right)
    import torch

    device = accelerator_info()["device"]
    a, b = (torch.as_tensor(value, dtype=torch.float32, device=device) for value in (left, right))
    result = torch.matmul(a, b).cpu().numpy()
    return result.astype(np.result_type(left.dtype, right.dtype), copy=False)
