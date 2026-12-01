"""Shifter inference engine."""

import os

__version__ = "0.1.0.dev0"

if os.name == "nt":
    # Windows extensions resolve their imports only from their own directory and
    # from directories registered here; the PATH environment variable is not used.
    # Register the CUDA toolkit bin directories so cuBLAS loads next to the engine.
    _dll_search_handles = []
    for _variable in ("CUDA_HOME", "CUDA_PATH"):
        _toolkit = os.environ.get(_variable)
        if not _toolkit:
            continue
        for _subdirectory in ("bin", os.path.join("bin", "x64")):
            _directory = os.path.join(_toolkit, _subdirectory)
            if os.path.isdir(_directory):
                _dll_search_handles.append(os.add_dll_directory(_directory))
