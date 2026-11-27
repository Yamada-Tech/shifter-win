# SPDX-License-Identifier: Apache-2.0
"""Compatibility entry point for offline callers of the Quant SDK patcher."""

from importlib.util import find_spec
import os
from pathlib import Path
import runpy


if __name__ == "__main__":
    override = os.environ.get("SHIFTER_QUANT_CUDA_INCLUDE_DIR")
    sibling = Path(__file__).resolve().parents[6] / "shifter-quant" / "include"
    package = find_spec("shifter_quant")
    installed = Path(package.origin).parent / "include" if package and package.origin else None
    for include in ((Path(override),) if override else (sibling, installed)):
        if include is not None:
            script = include / "shifter_quant/cuda/tools/specialize_e0m3.py"
            if script.is_file():
                runpy.run_path(str(script), run_name="__main__")
                break
    else:
        raise SystemExit("Set SHIFTER_QUANT_CUDA_INCLUDE_DIR to the matching Quant SDK")
