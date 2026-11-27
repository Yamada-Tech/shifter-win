# SPDX-License-Identifier: Apache-2.0
"""CUDA device operation plans and synchronous NumPy convenience calls."""

import ctypes as C
import math
import numpy as np
from . import _binding as B


class Options(C.Structure):
    _fields_ = [
        ("struct_size", C.c_size_t),
        ("device", C.c_int),
        ("activation", C.c_int),
        ("clipping_factor", C.c_float),
        ("protection_cap", C.c_uint32),
        ("token_tile", C.c_uint32),
        ("implementation", C.c_uint32),
        ("clipping_factors", C.c_void_p),
        ("clipping_count", C.c_size_t),
        ("passes", C.c_uint32),
        ("activation_append_bits", C.c_uint32),
    ]


class Info(C.Structure):
    _fields_ = [
        ("struct_size", C.c_size_t),
        ("device_major", C.c_int),
        ("device_minor", C.c_int),
        ("activation", C.c_int),
        ("implementation", C.c_char_p),
        ("resident_bytes", C.c_size_t),
    ]


_available = B.signature("shq_cuda_available", [], C.c_int)
_create = B.signature(
    "shq_cuda_create", [C.POINTER(B.Matrix), C.POINTER(Options), C.POINTER(C.c_void_p)]
)
_destroy = B.signature("shq_cuda_destroy", [C.c_void_p], None)
_info = B.signature("shq_cuda_get_info", [C.c_void_p, C.POINTER(Info)])
_execution = B.signature(
    "shq_cuda_execution", [C.c_void_p, C.c_size_t, C.POINTER(C.c_char_p)]
)
_workspace = B.signature(
    "shq_cuda_workspace_size", [C.c_void_p, C.c_size_t, C.POINTER(C.c_size_t)]
)
_host = B.signature(
    "shq_cuda_run_host", [C.c_void_p, C.c_void_p, C.c_size_t, C.c_void_p]
)
_run = B.signature(
    "shq_cuda_run",
    [
        C.c_void_p,
        C.c_void_p,
        C.c_int,
        C.c_size_t,
        C.c_void_p,
        C.c_void_p,
        C.c_size_t,
        C.c_void_p,
    ],
)
_create_phased = B.signature("shq_cuda_create_phased", [C.POINTER(B.Matrix), C.POINTER(Options), C.POINTER(C.c_void_p)])
_workspace_for = B.signature("shq_cuda_workspace_size_for", [C.c_void_p, C.c_int, C.c_size_t, C.POINTER(C.c_size_t)])
_execution_for = B.signature("shq_cuda_execution_for", [C.c_void_p, C.c_int, C.c_size_t, C.POINTER(C.c_char_p)])
_run_for = B.signature("shq_cuda_run_for", [C.c_void_p, C.c_int, C.c_void_p, C.c_int, C.c_size_t, C.c_void_p, C.c_void_p, C.c_size_t, C.c_void_p])

_alloc = B.signature("shq_cuda_allocate", [C.c_size_t, C.POINTER(C.c_void_p)])
_alloc_device = B.signature(
    "shq_cuda_allocate_on_device", [C.c_size_t, C.c_int, C.POINTER(C.c_void_p)]
)
_free = B.signature("shq_cuda_free", [C.c_void_p], None)
_upload = B.signature("shq_cuda_copy_to_device", [C.c_void_p, C.c_void_p, C.c_size_t])
_download = B.signature("shq_cuda_copy_to_host", [C.c_void_p, C.c_void_p, C.c_size_t])


class Support(C.Structure):
    _fields_ = (
        [
            ("struct_size", C.c_size_t),
            ("device_major", C.c_int),
            ("device_minor", C.c_int),
        ]
        + [
            (n, C.c_uint32)
            for n in (
                "a4_pass_mask",
                "a8",
                "a16",
                "specialization_eligible",
                "workspace_alignment",
            )
        ]
        + [("reason", C.c_char_p)]
    )


_query = B.signature(
    "shq_cuda_query", [C.c_uint64, C.c_size_t, C.c_size_t, C.c_int, C.POINTER(Support)]
)


def capabilities(codec, rows, columns, *, device=0):
    if (
        any(type(v) is not int or v <= 0 for v in (rows, columns))
        or type(device) is not int
        or device < 0
    ):
        raise ValueError("invalid geometry or device")
    selector, _ = B.CODECS[codec]
    result = Support()
    result.struct_size = C.sizeof(result)
    status = _query(selector, rows, columns, device, C.byref(result))
    if status not in (0, 2):
        B.check(status)
    return {
        "supported": status == 0,
        "reason": result.reason.decode(),
        "architecture": None
        if result.device_major < 0
        else f"sm_{result.device_major}{result.device_minor}",
        "a4_passes": tuple(
            p for p in (1, 2, 3) if result.a4_pass_mask & (1 << (p - 1))
        ),
        "a8": bool(result.a8),
        "a16": bool(result.a16),
        "specialization_eligible": bool(result.specialization_eligible),
        "workspace_alignment": result.workspace_alignment,
    }


def available():
    return _available() > 0


class DeviceBuffer:
    """Owning device allocation for explicit device-pointer integrations."""

    def __init__(self, nbytes, *, device=None):
        if type(nbytes) is not int or nbytes <= 0:
            raise ValueError("positive byte extent required")
        self.nbytes = nbytes
        self.pointer = C.c_void_p()
        if device is None:
            B.check(_alloc(nbytes, C.byref(self.pointer)))
        elif type(device) is int and device >= 0:
            B.check(_alloc_device(nbytes, device, C.byref(self.pointer)))
        else:
            raise ValueError("invalid device ordinal")

    @property
    def address(self):
        if not self.pointer.value:
            raise ValueError("device buffer is closed")
        return self.pointer.value

    def upload(self, array):
        x = np.ascontiguousarray(array)
        if x.nbytes > self.nbytes:
            raise ValueError("device buffer too small")
        B.check(_upload(self.address, B.ptr(x), x.nbytes))

    def download(self, shape, dtype=np.float32):
        x = np.empty(shape, dtype)
        if x.nbytes > self.nbytes:
            raise ValueError("device buffer too small")
        B.check(_download(B.ptr(x), self.address, x.nbytes))
        return x

    def close(self):
        if getattr(self, "pointer", None) and self.pointer.value:
            _free(self.pointer)
            self.pointer = C.c_void_p()

    def __del__(self):
        self.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class Linear:
    """Prepared CUDA linear operation; caller selects a numerical activation policy."""

    def __init__(
        self,
        weights,
        *,
        activation="auto",
        device=0,
        clipping_factor=None,
        protection_cap=0,
        token_tile=256,
        implementation="auto",
        passes=None,
        activation_append_bits=2,
        phased=False,
    ):
        policies = {"auto": 0, "a4": 4, "a8": 8, "a16": 16}
        implementations = {"auto": 0, "int8": 1, "e0m3": 2, "blas": 3, "compact": 4}
        if implementation not in implementations:
            raise ValueError("unsupported implementation override")
        if (
            activation not in policies
            or type(device) is not int
            or not 0 <= protection_cap <= 256
            or not 1 <= token_tile <= 4096
            or (passes is not None and (type(passes) is not int or passes not in (1, 2, 3)))
            or type(activation_append_bits) is not int
            or not 1 <= activation_append_bits <= 3
        ):
            raise ValueError("invalid CUDA plan options")
        if type(phased) is not bool or (phased and implementation != "auto"):
            raise ValueError("phased plans require automatic implementation selection")
        self.phased = phased
        self.passes = passes
        self.shape = (weights._rows, weights._columns)
        self._handle = C.c_void_p()
        if clipping_factor is None:
            clipping_factor = (
                getattr(weights, "metadata", {}).get("static_clipping", 1.0)
                if activation == "a4"
                else 1.0
            )
        factors = None
        if np.ndim(clipping_factor):
            factors = np.ascontiguousarray(clipping_factor, dtype=np.float32)
            if factors.shape != (len(weights.segments),):
                raise ValueError("one clipping factor per scale segment is required")
            clipping_factor = 1.0
        options = Options(
            C.sizeof(Options),
            device,
            policies[activation],
            clipping_factor,
            protection_cap,
            token_tile,
            implementations[implementation],
            B.ptr(factors),
            0 if factors is None else factors.size,
            0 if passes is None else passes,
            activation_append_bits,
        )
        view, segments, signs = weights._view()
        B.check((_create_phased if phased else _create)(C.byref(view), C.byref(options), C.byref(self._handle)))

    def _require_open(self):
        if not self._handle.value:
            raise ValueError("CUDA plan is closed")

    @property
    def info(self):
        self._require_open()
        info = Info()
        info.struct_size = C.sizeof(Info)
        B.check(_info(self._handle, C.byref(info)))
        return {
            "architecture": f"sm_{info.device_major}{info.device_minor}",
            "activation": f"a{info.activation}",
            "implementation": info.implementation.decode(),
            "resident_bytes": info.resident_bytes,
        }

    def _activation(self, activation):
        if activation is None:
            return 0
        if activation not in ("a4", "a8", "a16"):
            raise ValueError("explicit activation must be a4, a8 or a16")
        return {"a4": 4, "a8": 8, "a16": 16}[activation]

    def execution(self, tokens, *, activation=None):
        self._require_open()
        if type(tokens) is not int or tokens <= 0:
            raise ValueError("positive token count required")
        result = C.c_char_p()
        B.check(_execution_for(self._handle, self._activation(activation), tokens, C.byref(result)))
        return result.value.decode()

    def workspace_bytes(self, tokens, *, activation=None):
        self._require_open()
        if type(tokens) is not int or tokens <= 0:
            raise ValueError("positive token count required")
        size = C.c_size_t()
        B.check(_workspace_for(self._handle, self._activation(activation), tokens, C.byref(size)))
        return size.value

    def __call__(self, values):
        self._require_open()
        x = np.ascontiguousarray(values, dtype=np.float32)
        if x.ndim < 1 or x.shape[-1] != self.shape[1] or not np.isfinite(x).all():
            raise ValueError("invalid linear input")
        tokens = math.prod(x.shape[:-1])
        out = np.empty(x.shape[:-1] + (self.shape[0],), np.float32)
        B.check(_host(self._handle, B.ptr(x), tokens, B.ptr(out)))
        return out

    def run_device(
        self,
        input_address,
        output_address,
        tokens,
        workspace,
        *,
        dtype="float32",
        stream=0,
        activation=None,
    ):
        self._require_open()
        types = {"float32": 0, "float16": 1, "bfloat16": 2}
        if dtype not in types or not input_address or not output_address:
            raise ValueError("invalid device input")
        B.check(
            _run_for(
                self._handle,
                self._activation(activation),
                input_address,
                types[dtype],
                tokens,
                output_address,
                workspace.address,
                workspace.nbytes,
                stream,
            )
        )

    def close(self):
        if getattr(self, "_handle", None) and self._handle.value:
            _destroy(self._handle)
            self._handle = C.c_void_p()

    def __del__(self):
        self.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


_fit = B.signature(
    "shq_cuda_fit",
    [
        C.c_uint64,
        C.c_size_t,
        C.c_size_t,
        C.c_void_p,
        C.c_size_t,
        C.c_void_p,
        C.c_size_t,
        C.c_uint,
        C.c_int,
        C.c_void_p,
        C.c_size_t,
        C.c_void_p,
        C.c_size_t,
        C.c_void_p,
        C.c_size_t,
        C.c_void_p,
        C.c_size_t,
    ],
)


def quantize_cuda(
    values,
    codec,
    *,
    rotation=True,
    signs=None,
    seed=0,
    iterations=4,
    chunk_rows=16,
    device=0,
):
    from .tensor import QuantizedTensor

    if not available():
        raise ValueError("CUDA backend is unavailable")
    x = np.ascontiguousarray(values, dtype=np.float32)
    if x.ndim < 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("expected a nonempty finite tensor")
    cid, info = B.CODECS[codec]
    k = x.shape[-1]
    rows = math.prod(x.shape[:-1])
    if k % info.block_elements:
        raise ValueError(
            "the last dimension must be divisible by the format block size"
        )
    if signs is None and rotation:
        if k % 512:
            raise ValueError("H512 requires K divisible by 512")
        signs = (
            np.random.Generator(np.random.Philox(seed)).integers(0, 2, k, dtype=np.int8)
            * 2
            - 1
        )
    if signs is not None and (
        np.shape(signs) != (k,) or not np.isin(signs, [-1, 1]).all()
    ):
        raise ValueError("invalid signs")
    words = None if signs is None else B.bf16_words(signs)
    q = np.empty(x.shape, np.int8)
    r = np.empty(
        x.shape[:-1] + (k // info.group_size if info.group_bits else 0,), np.int8
    )
    co = np.empty(rows, np.uint16)
    ci = np.empty((1, k), np.uint16)
    B.check(
        _fit(
            cid,
            rows,
            k,
            B.ptr(x),
            x.size,
            B.ptr(words),
            0 if words is None else k,
            iterations,
            device,
            B.ptr(q),
            q.size,
            B.ptr(r),
            r.size,
            B.ptr(co),
            co.size,
            B.ptr(ci),
            ci.size,
        )
    )
    return QuantizedTensor.from_codes(
        q, r, codec, scale_out=co, scale_in=ci, signs=signs, scale_words=True
    )
