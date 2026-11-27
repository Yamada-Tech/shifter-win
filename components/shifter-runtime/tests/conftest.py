"""Shared include paths for native CUDA compiler probes."""

from importlib.util import find_spec
import os
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def quant_cuda_sdk():
    override = os.environ.get("SHIFTER_QUANT_CUDA_INCLUDE_DIR")
    sibling = Path(__file__).resolve().parents[2] / "shifter-quant" / "include"
    package = find_spec("shifter_quant")
    installed = Path(package.origin).parent / "include" if package and package.origin else None
    candidates = (Path(override),) if override else (sibling, installed)
    for candidate in candidates:
        if candidate and (candidate / "shifter_quant/cuda/packed_blas.cuh").is_file():
            return candidate
    pytest.fail("Set SHIFTER_QUANT_CUDA_INCLUDE_DIR to the matching Shifter Quant SDK")


@pytest.fixture(scope="session")
def quant_cuda_include(quant_cuda_sdk):
    return "-I" + str(quant_cuda_sdk)
