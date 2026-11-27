"""Private native-cache tensor layouts and exact byte geometry.

This module maps already-selected numeric words to their registered byte layout.
It deliberately does not quantize floating-point source weights or assign model
roles to tensors.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import prod
import operator
from types import MappingProxyType
from typing import Sequence


from .formats import (
    DirectFormat,
    PquantChannelFormat,
    Fp8BlockFormat,
    Fp8RowFormat,
    Nvfp4Format,
    Nf4Format,
    NumericFormat,
    QuantFormat,
    get_format,
)

PLANE_ALIGNMENT = 256
K_ALIGNMENT = 128


@dataclass(frozen=True, slots=True)
class Layout:
    name: str
    alignment: int
    formats: frozenset[str]


@dataclass(frozen=True, slots=True)
class RowSplitGeometry:
    n: int
    k: int
    k_pad: int
    groups_per_row: int
    base_bytes_per_group: int
    high_bytes_per_group: int
    base_row_bytes: int
    high_row_bytes: int
    scale_row_bytes: int
    base_offset: int
    base_bytes: int
    high_offset: int
    high_bytes: int
    scale_offset: int
    scale_bytes: int
    payload_bytes: int


@dataclass(frozen=True, slots=True)
class BlockScaleGeometry:
    matrices: int
    n: int
    k: int
    groups_per_row: int
    k_tiles: int
    code_plane_bytes: int
    scale_plane_offset: int
    scale_plane_bytes: int
    weight_divisor_offset: int
    payload_bytes: int


@dataclass(frozen=True, slots=True)
class Fp8BlockGeometry:
    matrices: int
    n: int
    k: int
    scale_rows: int
    scale_columns: int
    code_plane_bytes: int
    scale_plane_offset: int
    scale_plane_bytes: int
    payload_bytes: int


@dataclass(frozen=True, slots=True)
class RowScaleGeometry:
    n: int
    k: int
    code_plane_bytes: int
    scale_plane_offset: int
    scale_plane_bytes: int
    payload_bytes: int


@dataclass(frozen=True, slots=True)
class RowPagedGeometry:
    n: int
    k: int
    row_bytes: int
    rows_per_page: int
    page_count: int
    weight_divisor_offset: int
    payload_bytes: int

    def row_offset(self, row: int) -> int:
        if not 0 <= row < self.n:
            raise ValueError("row exceeds paged tensor")
        page, slot = divmod(row, self.rows_per_page)
        return page * 4096 + slot * self.row_bytes


CONTIGUOUS_LE_V1 = Layout("contiguous_le_v1", 256, frozenset(("bf16", "fp32", "int32")))
ROW_SPLIT_K128_V1 = Layout(
    "row_split_k128_v1",
    256,
    frozenset(("q4_g64_fp16", "q5_g64_fp16", "q6_g64_fp16", "q8_g32_fp16")),
)
BLOCK_SCALE_K16_M128X4_V1 = Layout(
    "block_scale_k16_m128x4_v1",
    256,
    frozenset(("nvfp4",)),
)
BATCHED_BLOCK_SCALE_K16_M128X4_V1 = Layout(
    "batched_block_scale_k16_m128x4_v1", 256, frozenset(("nvfp4",))
)
BLOCK_SCALE_M128_K128_V1 = Layout(
    "block_scale_m128_k128_v1",
    256,
    frozenset(("fp8_e4m3fn_block128x128_bf16",)),
)
ROW_SCALE_V1 = Layout(
    "row_scale_v1",
    256,
    frozenset(("fp8_e4m3fn_row_bf16",)),
)
ROW_PAGED_G16_4K_V1 = Layout(
    "row_paged_g16_4k_v1", 4096, frozenset(("nf4_g16_e4m3fn",))
)

PQ_CHANNEL_M128_V1 = Layout(
    "pq_channel_m128_v1", 256,
    frozenset(("pq_int4_g8_int4_bf16", "pq_int4_g4_int2_h512_bf16", "pq_int8_channel_bf16", "pq_int4_g8_int2_bf16", "pq_int5_g8_int2_bf16", "pq_int6_g8_int2_bf16", "pq_int4_g8_a1s1_bf16", "pq_int5_g8_a1s1_bf16", "pq_int6_g8_a1s1_bf16", "pq_int4_g16_a2s2_msb_bf16", "pq_int5_g16_a2s2_msb_bf16")),
)


PQ_CHANNEL_M128_H512_V1 = Layout("pq_channel_m128_h512_v1", 256, PQ_CHANNEL_M128_V1.formats - {"pq_int4_g4_int2_h512_bf16"})

PQ_CHANNEL_M128_A4_AFFINE_H512_V1 = Layout("pq_channel_m128_a4_affine_h512_v1",256,frozenset(("pq_int4_g8_int2_bf16","pq_int4_g8_int4_bf16")))

SHI4_BALANCED = tuple(Layout(f"shi4_balanced_h512_d{d}_v1", 256, frozenset(("pq_int4_g8_int4_bf16",))) for d in (1, 2))

def pquant_geometry(format, shape):
    numeric = _format(format)
    if not isinstance(numeric, PquantChannelFormat):
        raise ValueError("pquant layout requires integer channel format")
    n, k = _shape(shape, rank=2)
    if n % 128 or k % 512:
        raise ValueError("pquant native panel layout requires N%128=0, K%512=0")
    codes = n*k*numeric.bits//8
    high_offset = align_up(codes, 256)
    high_bytes = n*k*numeric.correction_bits//(8*numeric.correction_group) if numeric.correction_group else 0
    scale_offset = high_offset + align_up(high_bytes, 256)
    scale_row_bytes = 2*(128+k)
    scale_bytes = n//128*scale_row_bytes
    sign_offset = scale_offset+scale_bytes
    return dict(n=n,k=k,code_bytes=codes,high_offset=high_offset,high_bytes=high_bytes,
                scale_offset=scale_offset,scale_row_bytes=scale_row_bytes,scale_bytes=scale_bytes,
                sign_offset=sign_offset,payload_bytes=sign_offset+(2*k if numeric.rotation else 0))


PQ_CHANNEL_M128_BALANCED_H512_V1 = Layout(
    "pq_channel_m128_balanced_h512_v1", 256, frozenset({"pq_int8_channel_bf16"})
)

PACKED_BALANCED_H512 = Layout(
    "pq_channel_m128_packed_balanced_h512_v1", 256, frozenset({"pq_int8_channel_bf16"})
)

PACKED_PRODUCTS_H512 = Layout(
    "pq_channel_m128_packed_products_h512_v1", 256, PACKED_BALANCED_H512.formats
)

COMPACT_PRODUCTS_H512 = Layout(
    "pq_channel_m128_compact_products_h512_v1", 256, PACKED_BALANCED_H512.formats
)

PACKED_PRODUCT_LAYOUTS = (PACKED_PRODUCTS_H512, COMPACT_PRODUCTS_H512)


def signed_product_prepared_panel_bytes(k, products):
    correction = align_up(k // 8, 256)
    return 128 * ((k + (products - 1) * correction) // 2 + 4 * products + k // 8 + k // 64)


def signed_product_panel_bytes(k, products):
    prepared = signed_product_prepared_panel_bytes(k, products)
    if prepared < 128 * k:
        return prepared
    # Reserve only raw operands at widths where a prepared A4 tile cannot fit.
    return align_up(4 + 128 * k * 9 // 16, 256)

def packed_balanced_geometry(shape, encoded_bytes=None, *, code_bytes=None):
    g = pquant_geometry("pq_int8_channel_bf16", shape)
    n, k = g["n"], g["k"]
    panels = n // 128
    companions = g["scale_bytes"] + 2 * k * (1 + panels) + 4 * panels
    if code_bytes is None:
        if encoded_bytes is None:
            raise ValueError("packed balanced weights need an encoded size")
        code_bytes = encoded_bytes - companions
    panel_bytes = 128 * k
    compact_panel = panel_bytes * 10 // 32
    if (not panels * compact_panel <= code_bytes < panels * panel_bytes
            or code_bytes >= 1 << 30
            or code_bytes % 256):
        raise ValueError("invalid packed balanced weight extent")
    g.update(code_bytes=code_bytes, scale_offset=code_bytes,
             payload_bytes=code_bytes + companions)
    return g

LAYOUTS = MappingProxyType(
    {
        layout.name: layout
        for layout in (
            *SHI4_BALANCED,
            PQ_CHANNEL_M128_V1,
            PQ_CHANNEL_M128_H512_V1,
            PQ_CHANNEL_M128_BALANCED_H512_V1,
            PACKED_BALANCED_H512,
            PACKED_PRODUCTS_H512,
            COMPACT_PRODUCTS_H512,
            PQ_CHANNEL_M128_A4_AFFINE_H512_V1,
            CONTIGUOUS_LE_V1,
            ROW_SPLIT_K128_V1,
            BLOCK_SCALE_K16_M128X4_V1,
            BATCHED_BLOCK_SCALE_K16_M128X4_V1,
            BLOCK_SCALE_M128_K128_V1,
            ROW_SCALE_V1,
            ROW_PAGED_G16_4K_V1,
        )
    }
)


def align_up(value: int, alignment: int) -> int:
    if value < 0 or alignment <= 0:
        raise ValueError("align_up requires a nonnegative value and positive alignment")
    return (value + alignment - 1) // alignment * alignment


def get_layout(name: str) -> Layout:
    if name in ("shifter_library_v1","shifter_library_h512_v1"):
        return Layout(name,256,frozenset())
    try:
        return LAYOUTS[name]
    except KeyError:
        raise ValueError(f"unknown tensor layout: {name!r}") from None


def _format(value: str | NumericFormat) -> NumericFormat:
    if isinstance(value, str):
        return get_format(value)
    registered = get_format(value.name)
    if value != registered:
        raise ValueError(f"numeric format does not match registered {value.name!r}")
    return registered


def _layout(value: str | Layout) -> Layout:
    if isinstance(value, str):
        return get_layout(value)
    registered = get_layout(value.name)
    if value != registered:
        raise ValueError(f"layout does not match registered {value.name!r}")
    return registered


def _shape(value: Sequence[int], *, rank: int | None = None) -> tuple[int, ...]:
    dims = []
    for dim in value:
        if isinstance(dim, bool):
            raise ValueError("shape dimensions must be positive integers")
        try:
            item = operator.index(dim)
        except TypeError:
            raise ValueError("shape dimensions must be positive integers") from None
        if item <= 0:
            raise ValueError("shape dimensions must be positive integers")
        dims.append(item)
    result = tuple(dims)
    if rank is not None and len(result) != rank:
        raise ValueError(f"layout requires rank {rank}, got rank {len(result)}")
    return result


def row_split_geometry(
    format: str | QuantFormat, shape: Sequence[int]
) -> RowSplitGeometry:
    spec = _format(format)
    if not isinstance(spec, QuantFormat):
        raise ValueError("row_split_k128_v1 requires a grouped quantized format")
    n, k = _shape(shape, rank=2)
    k_pad = align_up(k, K_ALIGNMENT)
    groups_per_row = k_pad // spec.group_size
    base_bytes_per_group = spec.group_size if spec.bits == 8 else spec.group_size // 2
    high_bytes_per_group = (
        0 if spec.bits in (4, 8) else spec.group_size * (spec.bits - 4) // 8
    )
    base_row_bytes = groups_per_row * base_bytes_per_group
    high_row_bytes = groups_per_row * high_bytes_per_group
    scale_row_bytes = groups_per_row * 2
    base_bytes = n * base_row_bytes
    high_bytes = n * high_row_bytes
    scale_bytes = n * scale_row_bytes
    high_offset = align_up(base_bytes, PLANE_ALIGNMENT)
    scale_offset = high_offset + align_up(high_bytes, PLANE_ALIGNMENT)
    return RowSplitGeometry(
        n=n,
        k=k,
        k_pad=k_pad,
        groups_per_row=groups_per_row,
        base_bytes_per_group=base_bytes_per_group,
        high_bytes_per_group=high_bytes_per_group,
        base_row_bytes=base_row_bytes,
        high_row_bytes=high_row_bytes,
        scale_row_bytes=scale_row_bytes,
        base_offset=0,
        base_bytes=base_bytes,
        high_offset=high_offset,
        high_bytes=high_bytes,
        scale_offset=scale_offset,
        scale_bytes=scale_bytes,
        payload_bytes=scale_offset + scale_bytes,
    )


def block_scale_geometry(
    format: str | Nvfp4Format, shape: Sequence[int]
) -> BlockScaleGeometry:
    spec = _format(format)
    if not isinstance(spec, Nvfp4Format):
        raise ValueError("block_scale_k16_m128x4_v1 requires NVFP4")
    dims = _shape(shape)
    if len(dims) not in (2, 3):
        raise ValueError("NVFP4 requires [N,K] or [E,N,K]")
    n, k = dims[-2:]
    matrices = dims[0] if len(dims) == 3 else 1
    if n % 128 != 0 or k % 64 != 0:
        raise ValueError(
            "block_scale_k16_m128x4_v1 requires N divisible by 128 "
            "and K divisible by 64"
        )
    code_plane_bytes = matrices * n * k // 2
    scale_plane_offset = align_up(code_plane_bytes, PLANE_ALIGNMENT)
    scale_plane_bytes = matrices * n * k // spec.group_size
    weight_divisor_offset = scale_plane_offset + scale_plane_bytes
    return BlockScaleGeometry(
        matrices=matrices,
        n=n,
        k=k,
        groups_per_row=k // spec.group_size,
        k_tiles=k // 64,
        code_plane_bytes=code_plane_bytes,
        scale_plane_offset=scale_plane_offset,
        scale_plane_bytes=scale_plane_bytes,
        weight_divisor_offset=weight_divisor_offset,
        payload_bytes=weight_divisor_offset + 4 * matrices,
    )


def fp8_block_geometry(
    format: str | Fp8BlockFormat, shape: Sequence[int]
) -> Fp8BlockGeometry:
    spec = _format(format)
    if not isinstance(spec, Fp8BlockFormat):
        raise ValueError("block_scale_m128_k128_v1 requires block-scaled FP8")
    dims = _shape(shape)
    if len(dims) not in (2, 3):
        raise ValueError("block-scaled FP8 requires [N,K] or [E,N,K]")
    n, k = dims[-2:]
    if n % spec.block_rows or k % spec.block_columns:
        raise ValueError("block-scaled FP8 requires N and K divisible by 128")
    matrices = dims[0] if len(dims) == 3 else 1
    code_bytes = matrices * n * k
    offset = align_up(code_bytes, PLANE_ALIGNMENT)
    scale_rows, scale_columns = n // spec.block_rows, k // spec.block_columns
    scale_bytes = matrices * scale_rows * scale_columns * 2
    return Fp8BlockGeometry(
        matrices,
        n,
        k,
        scale_rows,
        scale_columns,
        code_bytes,
        offset,
        scale_bytes,
        offset + scale_bytes,
    )


def row_scale_geometry(
    format: str | Fp8RowFormat, shape: Sequence[int]
) -> RowScaleGeometry:
    spec = _format(format)
    if not isinstance(spec, Fp8RowFormat):
        raise ValueError("row_scale_v1 requires a row-scaled FP8 format")
    n, k = _shape(shape, rank=2)
    code_plane_bytes = n * k
    scale_plane_offset = align_up(code_plane_bytes, PLANE_ALIGNMENT)
    scale_plane_bytes = n * 2
    return RowScaleGeometry(
        n=n,
        k=k,
        code_plane_bytes=code_plane_bytes,
        scale_plane_offset=scale_plane_offset,
        scale_plane_bytes=scale_plane_bytes,
        payload_bytes=scale_plane_offset + scale_plane_bytes,
    )


def row_paged_geometry(
    format: str | Nf4Format, shape: Sequence[int]
) -> RowPagedGeometry:
    if not isinstance(_format(format), Nf4Format):
        raise ValueError("row_paged_g16_4k_v1 requires NF4 G16")
    n, k = _shape(shape, rank=2)
    if k % 16:
        raise ValueError("paged NF4 requires K divisible by 16")
    row_bytes = k // 2 + k // 16
    rows_per_page = 4096 // row_bytes
    if rows_per_page == 0:
        raise ValueError("encoded NF4 row exceeds 4096 bytes")
    pages = (n + rows_per_page - 1) // rows_per_page
    return RowPagedGeometry(
        n, k, row_bytes, rows_per_page, pages, pages * 4096, pages * 4096 + 4
    )


def encoded_size(
    layout: str | Layout,
    format: str | NumericFormat,
    shape: Sequence[int],
    *, encoded_bytes: int | None = None,
) -> int:
    layout_spec = _layout(layout)
    numeric_spec = _format(format)
    if layout_spec.name in ("shifter_library_v1","shifter_library_h512_v1"):
        from .library import geometry
        return geometry(numeric_spec,shape,layout_spec.name=="shifter_library_h512_v1")["payload_bytes"]
    if numeric_spec.name not in layout_spec.formats:
        raise ValueError(
            f"layout {layout_spec.name!r} does not accept format {numeric_spec.name!r}"
        )
    if layout_spec in SHI4_BALANCED:
        domains = SHI4_BALANCED.index(layout_spec) + 1
        n, k = _shape(shape, rank=2)
        if n % (128 * domains):
            raise ValueError("SHI4 domains must contain complete 128-row panels")
        return pquant_geometry(numeric_spec, shape)["scale_offset"] + 2*n + 2*k*(1+2*domains)
    if layout_spec is PQ_CHANNEL_M128_A4_AFFINE_H512_V1:
        return pquant_geometry(numeric_spec, shape)["payload_bytes"] + 2*shape[-1] + 4*shape[-2]
    if layout_spec in (PACKED_BALANCED_H512, *PACKED_PRODUCT_LAYOUTS):
        return packed_balanced_geometry(shape, encoded_bytes)["payload_bytes"]
    if layout_spec is PQ_CHANNEL_M128_BALANCED_H512_V1:
        return pquant_geometry(numeric_spec, shape)["payload_bytes"] + 2 * shape[-1] * (1 + shape[-2] // 128)
    if layout_spec is PQ_CHANNEL_M128_H512_V1:
        return pquant_geometry(numeric_spec, shape)["payload_bytes"] + 2*shape[-1]
    if layout_spec is PQ_CHANNEL_M128_V1:
        return pquant_geometry(numeric_spec, shape)["payload_bytes"]
    if layout_spec is CONTIGUOUS_LE_V1:
        if not isinstance(numeric_spec, DirectFormat):
            raise ValueError("contiguous_le_v1 requires a direct format")
        dims = _shape(shape)
        if len(dims) > 16:
            raise ValueError("contiguous_le_v1 supports rank 0 through 16")
        return prod(dims) * numeric_spec.word_bytes
    if layout_spec is ROW_SPLIT_K128_V1:
        if not isinstance(numeric_spec, QuantFormat):
            raise ValueError("row_split_k128_v1 requires a grouped quantized format")
        return row_split_geometry(numeric_spec, shape).payload_bytes
    if layout_spec in (BLOCK_SCALE_K16_M128X4_V1, BATCHED_BLOCK_SCALE_K16_M128X4_V1):
        if not isinstance(numeric_spec, Nvfp4Format):
            raise ValueError("block_scale_k16_m128x4_v1 requires NVFP4")
        _shape(shape, rank=2 if layout_spec is BLOCK_SCALE_K16_M128X4_V1 else 3)
        return block_scale_geometry(numeric_spec, shape).payload_bytes
    if layout_spec is BLOCK_SCALE_M128_K128_V1:
        return fp8_block_geometry(numeric_spec, shape).payload_bytes
    if layout_spec is ROW_SCALE_V1:
        if not isinstance(numeric_spec, Fp8RowFormat):
            raise ValueError("row_scale_v1 requires a row-scaled FP8 format")
        return row_scale_geometry(numeric_spec, shape).payload_bytes
    if layout_spec is ROW_PAGED_G16_4K_V1:
        return row_paged_geometry(numeric_spec, shape).payload_bytes
    raise ValueError(f"unsupported tensor layout: {layout_spec.name!r}")
