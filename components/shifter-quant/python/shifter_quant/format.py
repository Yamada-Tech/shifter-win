# SPDX-License-Identifier: Apache-2.0
"""Immutable, parameterized integer reconstruction descriptors."""

from dataclasses import dataclass
import ctypes as C
import re
from . import _binding as B


class NativeFormat(C.Structure):
    _fields_ = (
        [("struct_size", C.c_size_t)]
        + [
            (n, C.c_uint32)
            for n in (
                "base_bits",
                "group_size",
                "append_bits",
                "shift_bits",
                "group_signed",
                "drop_lsb_bits",
                "saturate",
            )
        ]
        + [("clamp_min", C.c_int32), ("clamp_max", C.c_int32)]
    )


_make = B.signature("shq_make_codec", [C.POINTER(NativeFormat), C.POINTER(C.c_uint64)])
_get = B.signature("shq_get_format", [C.c_uint64, C.POINTER(NativeFormat)])


@dataclass(frozen=True)
class Format:
    base_bits: int
    group_size: int
    append_bits: int
    shift_bits: int = 0
    signed: bool = False
    drop_lsb_bits: int | None = None
    clamp: tuple[int, int] | None = None

    def __post_init__(self):
        for value in (
            self.base_bits,
            self.group_size,
            self.append_bits,
            self.shift_bits,
        ):
            if type(value) is not int or not 0 <= value <= 0xFFFFFFFF:
                raise ValueError("format dimensions must be unsigned 32-bit integers")
        if type(self.signed) is not bool:
            raise ValueError("signed must be boolean")
        if self.drop_lsb_bits is not None and (
            type(self.drop_lsb_bits) is not int or not 0 <= self.drop_lsb_bits <= 24
        ):
            raise ValueError("invalid low-bit reduction")
        if self.clamp is not None and (
            not isinstance(self.clamp, (tuple, list))
            or len(self.clamp) != 2
            or any(type(x) is not int or not -128 <= x <= 127 for x in self.clamp)
        ):
            raise ValueError("invalid clamp")
        if self.clamp is not None:
            object.__setattr__(self, "clamp", tuple(self.clamp))
        # The native factory validates the complete arithmetic and operand range.
        self._native()

    @classmethod
    def sq(cls, bits, group=8, append=1, shift=1, *, drop_lsb_bits=None, clamp=None):
        return cls(bits, group, append, shift, False, drop_lsb_bits, clamp)

    @classmethod
    def shi(
        cls,
        bits,
        group=8,
        correction_bits=None,
        *,
        signed=True,
        drop_lsb_bits=0,
        clamp="auto",
    ):
        correction = (
            min(bits, 4)
            if correction_bits is None and type(bits) is int
            else correction_bits
        )
        if (
            type(bits) is not int
            or not 2 <= bits <= 6
            or type(correction) is not int
            or not 0 <= correction <= 4
        ):
            raise ValueError("invalid base or correction width")
        if type(signed) is not bool:
            raise ValueError("signed must be boolean")
        if correction == 0:
            signed = False
        if clamp == "auto":
            lo = (
                -(1 << (bits - 1)) * (1 << correction) - (1 << (correction - 1))
                if signed and correction
                else -(1 << (bits - 1)) * (1 << correction)
            )
            hi = ((1 << (bits - 1)) - 1) * (1 << correction) + (
                (1 << (correction - int(signed))) - 1 if correction else 0
            )
            clamp = (-128, 127) if lo < -128 or hi > 127 else None
        return cls(bits, group, correction, 0, signed, drop_lsb_bits, clamp)

    def _native(self):
        n = NativeFormat()
        n.struct_size = C.sizeof(n)
        n.base_bits, n.group_size, n.append_bits, n.shift_bits = (
            self.base_bits,
            self.group_size,
            self.append_bits,
            self.shift_bits,
        )
        n.group_signed = int(self.signed)
        n.drop_lsb_bits = (
            0xFFFFFFFF if self.drop_lsb_bits is None else self.drop_lsb_bits
        )
        n.saturate = int(self.clamp is not None)
        n.clamp_min, n.clamp_max = self.clamp if self.clamp is not None else (0, 0)
        selector = C.c_uint64()
        B.check(_make(C.byref(n), C.byref(selector)))
        resolved = NativeFormat()
        resolved.struct_size = C.sizeof(resolved)
        B.check(_get(selector.value, C.byref(resolved)))
        return selector.value, resolved

    @property
    def selector(self):
        return self._native()[0]

    @property
    def info(self):
        result = B.Info()
        result.struct_size = C.sizeof(result)
        B.check(B.get_info(self.selector, C.byref(result)))
        return result

    @property
    def name(self):
        info = self.info
        if self.selector in (preset[0] for preset in B._NAMED.values()):
            return info.name.decode()
        _, n = self._native()
        family = "sq" if n.shift_bits else "shi"
        bounds = f"clamp{n.clamp_min}-{n.clamp_max}" if n.saturate else "raw"
        return f"{family}{n.base_bits}-g{n.group_size}-a{n.append_bits}s{n.shift_bits}-d{n.drop_lsb_bits}-{'s' if n.group_signed else 'u'}-{bounds}-v1"

    def as_dict(self):
        _, n = self._native()
        return {
            "version": 1,
            "base_bits": n.base_bits,
            "group_size": n.group_size,
            "append_bits": n.append_bits,
            "shift_bits": n.shift_bits,
            "signed": bool(n.group_signed),
            "drop_lsb_bits": n.drop_lsb_bits,
            "clamp": [n.clamp_min, n.clamp_max] if n.saturate else None,
        }

    @classmethod
    def from_dict(cls, value):
        expected = {
            "version",
            "base_bits",
            "group_size",
            "append_bits",
            "shift_bits",
            "signed",
            "drop_lsb_bits",
            "clamp",
        }
        if (
            not isinstance(value, dict)
            or set(value) != expected
            or type(value["version"]) is not int
            or value["version"] != 1
        ):
            raise ValueError("unsupported format descriptor")
        return cls(
            value["base_bits"],
            value["group_size"],
            value["append_bits"],
            value["shift_bits"],
            value["signed"],
            value["drop_lsb_bits"],
            None if value["clamp"] is None else tuple(value["clamp"]),
        )

    @classmethod
    def parse(cls, value):
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise ValueError("expected a Format or format name")
        if value in B._NAMED:
            selector, _ = B._NAMED[value]
            n = NativeFormat()
            n.struct_size = C.sizeof(n)
            B.check(_get(selector, C.byref(n)))
            # INT8 is an auxiliary named codec, not a new SQ8 family.
            if n.base_bits == 8:
                return None
            return cls(
                n.base_bits,
                n.group_size,
                n.append_bits,
                n.shift_bits,
                bool(n.group_signed),
                n.drop_lsb_bits,
                (n.clamp_min, n.clamp_max) if n.saturate else None,
            )
        short = re.fullmatch(r"SQ([2-6])[_-]G(\d+)[_-]A(\d+)S(\d+)", value, re.I)
        if short:
            return cls.sq(*(int(x) for x in short.groups()))
        short = re.fullmatch(r"SHI([2-4])[_-]G(\d+)", value, re.I)
        if short:
            return cls.shi(*(int(x) for x in short.groups()))
        full = re.fullmatch(
            r"(?:sq|shi)([2-6])-g(\d+)-a(\d+)s(\d+)-d(\d+)-(s|u)-(raw|clamp(-?\d+)-(-?\d+))-v1",
            value,
        )
        if full:
            x, g, a, s, d, sign, bounds, lo, hi = full.groups()
            return cls(
                int(x),
                int(g),
                int(a),
                int(s),
                sign == "s",
                int(d),
                None if bounds == "raw" else (int(lo), int(hi)),
            )
        raise ValueError("unsupported format name")
