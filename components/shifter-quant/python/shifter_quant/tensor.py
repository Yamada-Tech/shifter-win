# SPDX-License-Identifier: Apache-2.0
"""Quantized tensor representation and portable operations."""

import ctypes as C
import math
import numpy as np
from . import _binding as B


def codecs():
    """Return named presets; parameterized Format descriptors are also supported."""
    return tuple(B.CODECS)


def hadamard(values, signs, *, inverse=False):
    x = np.ascontiguousarray(values, dtype=np.float32)
    if x.ndim < 1:
        raise ValueError("expected at least one tensor dimension")
    s = np.asarray(signs)
    if s.shape != (x.shape[-1],) or not np.isin(s, [-1, 1]).all():
        raise ValueError("signs must be a length-K vector containing only -1 and +1")
    words = B.bf16_words(s)
    result = np.empty_like(x)
    B.check(
        B.h512(
            math.prod(x.shape[:-1]),
            x.shape[-1],
            B.ptr(x),
            x.size,
            B.ptr(words),
            words.size,
            B.ptr(result),
            result.size,
            int(inverse),
        )
    )
    return result


class QuantizedTensor:
    """Own packed codes and all numerical companions; operations borrow them."""

    __array_priority__ = 1000

    def __init__(
        self,
        codec,
        shape,
        data,
        *,
        scale_out=None,
        scale_in=None,
        segments=None,
        signs=None,
        scale_words=False,
    ):
        if codec not in B.CODECS:
            raise ValueError("unsupported codec")
        shape = tuple(shape)
        if not shape or any(type(d) is not int or d <= 0 for d in shape):
            raise ValueError("shape must contain positive integer dimensions")
        self._codec, self._shape = (
            (codec if isinstance(codec, str) else codec.name),
            shape,
        )
        self._id, self._info = B.CODECS[codec]
        from .format import Format

        self._format = Format.parse(codec)
        self._rows, self._columns = math.prod(shape[:-1]), shape[-1]
        size = C.c_size_t()
        B.check(B.packed_size(self._id, self._rows, self._columns, C.byref(size)))
        self.data = np.frombuffer(bytes(data), dtype=np.uint8).copy()
        if self.data.size != size.value:
            raise ValueError("packed extent does not match shape")

        def scales(v, default):
            if v is None:
                return B.bf16_words(default)
            if scale_words:
                raw = np.asarray(v)
                if raw.dtype != np.uint16:
                    raise ValueError("scale words must have uint16 dtype")
                return np.array(raw, copy=True, order="C")
            return B.bf16_words(v)

        self.scale_out = scales(scale_out, np.ones(self._rows, np.float32))
        self.scale_in = scales(scale_in, np.ones((1, self._columns), np.float32))
        if (
            self.scale_out.shape != (self._rows,)
            or self.scale_in.ndim != 2
            or self.scale_in.shape[1] != self._columns
        ):
            raise ValueError("invalid channel-scale geometry")
        self.segments = tuple(
            tuple(int(x) for x in segment)
            for segment in (segments if segments is not None else [(0, self._rows, 0)])
        )
        if any(len(x) != 3 or any(v < 0 for v in x) for x in self.segments):
            raise ValueError("invalid scale segments")
        self.signs = (
            None if signs is None else np.array(signs, dtype=np.float32, copy=True)
        )
        if self.signs is not None and (
            self.signs.shape != (self._columns,)
            or not np.isin(self.signs, [-1, 1]).all()
        ):
            raise ValueError("invalid signs")
        # Native validation covers companions, segment coverage and finite arithmetic.
        self.validate()

    @property
    def codec(self):
        return self._codec

    @property
    def shape(self):
        return self._shape

    @property
    def format(self):
        return self._format

    @classmethod
    def from_codes(cls, base, groups, codec, **companions):
        if codec not in B.CODECS:
            raise ValueError("unsupported codec")
        q, r = np.asarray(base), np.asarray(groups)
        cid, info = B.CODECS[codec]
        if q.ndim < 1 or q.dtype.kind not in "iu" or r.dtype.kind not in "iu":
            raise ValueError("integer bases and groups are required")
        if (
            not q.size
            or q.shape[-1] % info.group_size
            or r.shape
            != q.shape[:-1]
            + (q.shape[-1] // info.group_size if info.group_bits else 0,)
        ):
            raise ValueError("invalid grouped-code shape")
        lo, hi = -(1 << (info.base_bits - 1)), (1 << (info.base_bits - 1)) - 1
        rlo = -(1 << (info.group_bits - 1)) if info.group_signed else 0
        rhi = (1 << (info.group_bits - int(info.group_signed))) - 1
        if np.any(q < lo) or np.any(q > hi) or np.any(r < rlo) or np.any(r > rhi):
            raise ValueError("code outside declared range")
        q, r = (
            np.ascontiguousarray(q, dtype=np.int8),
            np.ascontiguousarray(r, dtype=np.int8),
        )
        rows, k = math.prod(q.shape[:-1]), q.shape[-1]
        size = C.c_size_t()
        B.check(B.packed_size(cid, rows, k, C.byref(size)))
        data = np.empty(size.value, np.uint8)
        B.check(
            B.pack(
                cid, rows, k, B.ptr(q), q.size, B.ptr(r), r.size, B.ptr(data), data.size
            )
        )
        return cls(codec, q.shape, data, **companions)

    def _check_buffers(self):
        for array, dtype in (
            (self.data, np.uint8),
            (self.scale_out, np.uint16),
            (self.scale_in, np.uint16),
        ):
            if (
                not isinstance(array, np.ndarray)
                or array.dtype != dtype
                or not array.flags.c_contiguous
            ):
                raise ValueError(
                    "numerical buffers must retain their declared dtype and contiguous layout"
                )
        if (
            self.data.ndim != 1
            or self.scale_out.shape != (self._rows,)
            or self.scale_in.ndim != 2
            or self.scale_in.shape[1] != self._columns
        ):
            raise ValueError("invalid numerical buffer geometry")

    def codes(self):
        self._check_buffers()
        q = np.empty(self.shape, np.int8)
        r = np.empty(
            self.shape[:-1]
            + (self._columns // self._info.group_size if self._info.group_bits else 0,),
            np.int8,
        )
        B.check(
            B.unpack(
                self._id,
                self._rows,
                self._columns,
                B.ptr(self.data),
                self.data.size,
                B.ptr(q),
                q.size,
                B.ptr(r),
                r.size,
            )
        )
        return q, r

    def decode_operands(self):
        self._check_buffers()
        result = np.empty(self.shape, np.int8)
        B.check(
            B.decode(
                self._id,
                self._rows,
                self._columns,
                B.ptr(self.data),
                self.data.size,
                B.ptr(result),
                result.size,
            )
        )
        return result

    def _view(self):
        self._check_buffers()
        segments = (B.Segment * len(self.segments))(
            *(B.Segment(*s) for s in self.segments)
        )
        signs = None if self.signs is None else B.bf16_words(self.signs)
        m = B.Matrix(
            C.sizeof(B.Matrix),
            self._id,
            self._rows,
            self._columns,
            B.ptr(self.data),
            self.data.size,
            B.ptr(self.scale_out),
            self.scale_out.size,
            B.ptr(self.scale_in),
            self.scale_in.size,
            len(self.scale_in),
            C.cast(segments, C.c_void_p),
            len(self.segments),
            B.ptr(signs),
            0 if signs is None else signs.size,
        )
        return m, segments, signs

    def validate(self):
        view, segments, signs = self._view()
        B.check(B.validate(C.byref(view)))

    def dequantize(self, dtype=np.float32):
        if np.dtype(dtype) not in (
            np.dtype("float16"),
            np.dtype("float32"),
            np.dtype("float64"),
        ):
            raise ValueError("dequantization requires a floating-point dtype")
        result = np.empty(self.shape, np.float32)
        view, segments, signs = self._view()
        B.check(B.dequant(C.byref(view), B.ptr(result), result.size))
        return result.astype(dtype, copy=False)

    def copy(self):
        result = QuantizedTensor(
            self.codec,
            self.shape,
            self.data,
            scale_out=self.scale_out,
            scale_in=self.scale_in,
            segments=self.segments,
            signs=self.signs,
            scale_words=True,
        )
        if hasattr(self, "metadata"):
            import copy

            result.metadata = copy.deepcopy(self.metadata)
        return result

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        if (
            not shape
            or any(type(x) is not int or x <= 0 for x in shape)
            or shape[-1] != self._columns
            or math.prod(shape) != math.prod(self.shape)
        ):
            raise ValueError(
                "packed reshape must preserve the last dimension and element count"
            )
        result = self.copy()
        result._shape = tuple(shape)
        return result

    def __array__(self, dtype=None, copy=None):
        if copy is False:
            raise ValueError("dequantization requires an ordinary-tensor allocation")
        return self.dequantize(np.float32 if dtype is None else dtype)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        ordinary = [
            x.dequantize() if isinstance(x, QuantizedTensor) else x for x in inputs
        ]
        destinations = kwargs.pop("out", None)
        result = getattr(ufunc, method)(*ordinary, **kwargs)
        if destinations is None:
            return result
        results = result if isinstance(result, tuple) else (result,)
        if len(results) != len(destinations):
            raise ValueError("output count mismatch")
        for dest, value in zip(destinations, results):
            if isinstance(dest, QuantizedTensor):
                from .quantization import quantize

                replacement = quantize(
                    value, dest.codec, signs=dest.signs, rotation=dest.signs is not None
                )
                dest.__dict__.update(replacement.__dict__)
            elif dest is not None:
                np.copyto(dest, value)
        return destinations[0] if len(destinations) == 1 else destinations

    def __add__(self, other):
        return np.add(self, other)

    def __mul__(self, other):
        return np.multiply(self, other)

    def __iadd__(self, other):
        return np.add(self, other, out=(self,))

    def __imul__(self, other):
        return np.multiply(self, other, out=(self,))
