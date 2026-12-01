# SPDX-License-Identifier: Apache-2.0
"""Bindings to the package-owned native library."""

from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
import ctypes as C
import os
import numpy as np


def _register_windows_dll_directories():
    """Register CUDA runtime directories for this extension's imports.

    Windows does not search PATH when resolving a loaded module's dependencies,
    so both a machine-wide toolkit and NVIDIA's pip wheel layout are registered.
    """
    handles = []
    roots = [value for value in (os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH")) if value]
    site_packages = Path(__file__).resolve().parents[1]
    roots.extend(str(root) for root in sorted((site_packages / "nvidia").glob("*")) if (root / "bin").is_dir())
    for root in dict.fromkeys(roots):
        for suffix in (Path("bin"), Path("bin") / "x64", Path("bin") / "x86_64"):
            directory = Path(root) / suffix
            if directory.is_dir():
                handles.append(os.add_dll_directory(str(directory)))
    return handles


_dll_search_handles = _register_windows_dll_directories() if os.name == "nt" else []

_size = C.c_size_t


class Info(C.Structure):
    _fields_ = (
        [("struct_size", _size), ("name", C.c_char_p)]
        + [
            (name, C.c_uint32)
            for name in (
                "base_bits",
                "group_size",
                "group_bits",
                "group_signed",
                "block_elements",
                "block_bytes",
                "append_bits",
                "shift_bits",
                "drop_lsb_bits",
                "saturate",
            )
        ]
        + [("clamp_min", C.c_int32), ("clamp_max", C.c_int32)]
    )


class Segment(C.Structure):
    _fields_ = [(name, _size) for name in ("row_begin", "row_end", "scale_index")]


class Matrix(C.Structure):
    _fields_ = [
        ("struct_size", _size),
        ("codec", C.c_uint64),
        ("rows", _size),
        ("columns", _size),
        ("data", C.c_void_p),
        ("data_bytes", _size),
        ("scale_out", C.c_void_p),
        ("scale_out_count", _size),
        ("scale_in", C.c_void_p),
        ("scale_in_count", _size),
        ("scale_in_rows", _size),
        ("segments", C.c_void_p),
        ("segment_count", _size),
        ("signs", C.c_void_p),
        ("signs_count", _size),
    ]


_candidates = [
    path for suffix in EXTENSION_SUFFIXES
    if (path := Path(__file__).with_name("_shifter_quant" + suffix)).is_file()
]
if len(_candidates) != 1:
    raise ImportError("Install shifter-quant to build its native library")
lib = C.CDLL(str(_candidates[0]))
lib.shq_abi_version.restype = C.c_uint32
if lib.shq_abi_version() != 3:
    raise ImportError("Incompatible native ABI; rebuild the installed package")
lib.shq_status_string.argtypes = [C.c_int]
lib.shq_status_string.restype = C.c_char_p


def signature(name, args, result=C.c_int):
    fn = getattr(lib, name)
    fn.argtypes, fn.restype = args, result
    return fn


validate = signature("shq_validate_matrix", [C.POINTER(Matrix)])
get_info = signature("shq_get_codec_info", [C.c_uint64, C.POINTER(Info)])
packed_size = signature("shq_packed_size", [C.c_uint64, _size, _size, C.POINTER(_size)])
pack = signature(
    "shq_pack",
    [C.c_uint64, _size, _size, C.c_void_p, _size, C.c_void_p, _size, C.c_void_p, _size],
)
unpack = signature(
    "shq_unpack",
    [C.c_uint64, _size, _size, C.c_void_p, _size, C.c_void_p, _size, C.c_void_p, _size],
)
decode = signature(
    "shq_decode_i8", [C.c_uint64, _size, _size, C.c_void_p, _size, C.c_void_p, _size]
)
h512 = signature(
    "shq_h512_f32",
    [_size, _size, C.c_void_p, _size, C.c_void_p, _size, C.c_void_p, _size, C.c_int],
)
dequant = signature("shq_dequantize_f32", [C.POINTER(Matrix), C.c_void_p, _size])


def check(status):
    if status:
        error = lib.shq_status_string(status).decode()
        if status == 7:
            raise MemoryError(error)
        raise ValueError(error)


_NAMED = {}
for _id in range(1, 13):
    _info = Info()
    _info.struct_size = C.sizeof(Info)
    check(get_info(_id, C.byref(_info)))
    _NAMED[_info.name.decode()] = (_id, _info)


def ptr(array):
    return None if array is None else array.ctypes.data


def bf16_words(values):
    values = np.array(values, dtype=np.float32, copy=True, order="C")
    if not np.isfinite(values).all():
        raise ValueError("scales must be finite")
    bits = values.view(np.uint32)
    result = ((bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
    if not np.isfinite(expand_bf16(result)).all():
        raise ValueError("scales exceed BF16 range")
    return result


def expand_bf16(words):
    return (np.asarray(words, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


from collections.abc import Mapping


class _Formats(Mapping):
    def __iter__(self):
        return iter(_NAMED)

    def __len__(self):
        return len(_NAMED)

    def __contains__(self, name):
        try:
            self[name]
            return True
        except (ValueError, TypeError, OverflowError):
            return False

    def __getitem__(self, name):
        if isinstance(name, str) and name in _NAMED:
            return _NAMED[name]
        from .format import Format

        f = Format.parse(name)
        return f.selector, f.info


CODECS = _Formats()
