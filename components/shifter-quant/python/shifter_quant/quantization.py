# SPDX-License-Identifier: Apache-2.0
"""Calibration-free grouped fitting with explicit BF16 scale rounding."""

import numpy as np
from . import _binding as B
from .tensor import QuantizedTensor, hadamard


def _mapping(info, state):
    q = np.arange(
        -(1 << (info.base_bits - 1)), 1 << (info.base_bits - 1), dtype=np.int32
    )
    if info.shift_bits:
        p = (q * (1 << info.append_bits) + (state & ((1 << info.append_bits) - 1))) * (
            1 << (state >> info.append_bits)
        )
    else:
        p = q * (1 << info.append_bits) + state
    p = np.floor_divide(p, 1 << info.drop_lsb_bits)
    if info.saturate:
        p = np.clip(p, info.clamp_min, info.clamp_max)
    values, indices = np.unique(p, return_index=True)
    return values.astype(np.float32), q[indices].astype(np.int8)


def quantize(
    values,
    codec="sq4-g8-a1s1-v1",
    *,
    rotation=True,
    signs=None,
    seed=0,
    iterations=4,
    chunk_rows=16,
    device="auto",
):
    """Fit codes and BF16 channel scales without a calibration dataset.

    CPU reference fitting is deterministic for a fixed configuration. Supplied
    signs are persisted exactly; a seed is used only to choose new signs.
    """
    if (
        codec not in B.CODECS
        or type(iterations) is not int
        or not 0 <= iterations <= 64
        or type(chunk_rows) is not int
        or chunk_rows < 1
    ):
        raise ValueError("invalid fitting configuration")
    if device == "auto":
        from .cuda import available

        device = "cuda" if available() else "cpu"
    if device != "cpu":
        if not isinstance(device, str) or not (
            device == "cuda" or (device.startswith("cuda:") and device[5:].isdigit())
        ):
            raise ValueError("device must be auto, cpu, cuda or cuda:<ordinal>")
        from .cuda import quantize_cuda

        return quantize_cuda(
            values,
            codec,
            rotation=rotation,
            signs=signs,
            seed=seed,
            iterations=iterations,
            chunk_rows=chunk_rows,
            device=0 if device == "cuda" else int(device[5:]),
        )
    w = np.asarray(values, dtype=np.float32)
    if w.ndim < 1 or not w.size or not np.isfinite(w).all():
        raise ValueError("expected a nonempty finite tensor")
    info = B.CODECS[codec][1]
    shape, k = w.shape, w.shape[-1]
    if k % info.block_elements:
        raise ValueError(
            "the last dimension must be divisible by the format block size"
        )
    if signs is None and rotation:
        if k % 512:
            raise ValueError("H512 requires the last dimension divisible by 512")
        signs = (
            np.random.Generator(np.random.Philox(seed)).integers(0, 2, k, dtype=np.int8)
            * 2
            - 1
        )
    if signs is not None:
        w = hadamard(w, signs)
    w = w.reshape(-1, k)
    rmin = -(1 << (info.group_bits - 1)) if info.group_signed else 0
    rmax = (1 << (info.group_bits - int(info.group_signed))) - 1
    tables = [(state, *_mapping(info, state)) for state in range(rmin, rmax + 1)]
    extent = max(float(np.abs(p).max()) for _, p, _ in tables)
    ci = np.ones(k, np.float32)
    best_loss, best = float("inf"), None
    for iteration in range(iterations + 1):
        qo = np.empty(w.shape, np.int8)
        ro = np.empty((len(w), k // info.group_size), np.int8)
        co = np.empty(len(w), np.float32)
        for begin in range(0, len(w), chunk_rows):
            target = w[begin : begin + chunk_rows]
            x = target / ci
            peak = np.maximum(np.abs(x).max(axis=1), np.float32(1e-30))
            best_row = np.full(len(x), np.inf, np.float64)
            for candidate in range(13):
                scale = B.expand_bf16(
                    B.bf16_words(
                        np.maximum(
                            peak * ((1 - 0.04 * candidate) / extent), np.float32(1e-30)
                        )
                    )
                )
                z = x / scale[:, None]
                group_loss = np.full((len(x), k // info.group_size), np.inf, np.float64)
                qs = np.zeros(x.shape, np.int8)
                rs = np.zeros(group_loss.shape, np.int8)
                for state, ps, codes in tables:
                    right = np.searchsorted(ps, z).clip(0, len(ps) - 1)
                    left = np.maximum(right - 1, 0)
                    chosen = np.where(
                        np.abs(z - ps[left]) <= np.abs(z - ps[right]), left, right
                    )
                    p = ps[chosen]
                    error = (target - p * scale[:, None] * ci).astype(np.float64) ** 2
                    loss = error.reshape(len(x), -1, info.group_size).sum(axis=2)
                    better = loss < group_loss
                    qs = np.where(
                        np.repeat(better, info.group_size, axis=1), codes[chosen], qs
                    )
                    rs = np.where(better, state, rs).astype(np.int8)
                    group_loss = np.minimum(group_loss, loss)
                row_loss = group_loss.sum(axis=1)
                better = row_loss < best_row
                qo[begin : begin + len(x)] = np.where(
                    better[:, None], qs, qo[begin : begin + len(x)]
                )
                ro[begin : begin + len(x)] = np.where(
                    better[:, None], rs, ro[begin : begin + len(x)]
                )
                co[begin : begin + len(x)] = np.where(
                    better, scale, co[begin : begin + len(x)]
                )
                best_row = np.minimum(best_row, row_loss)
        zero = np.all(w == 0, axis=1)
        qo[zero], ro[zero], co[zero] = 0, 0, 1
        fitted = QuantizedTensor.from_codes(
            qo.reshape(shape),
            ro.reshape(shape[:-1] + (k // info.group_size,))
            if info.group_bits
            else np.empty(shape[:-1] + (0,), np.int8),
            codec,
            scale_out=co,
            scale_in=ci[None, :],
            signs=signs,
        )
        # The stored matrix is already fitted in the rotated basis; compare there.
        p = fitted.decode_operands().reshape(w.shape).astype(np.float32) * co[:, None]
        loss = float(np.square((w - p * ci).astype(np.float64)).sum())
        if loss < best_loss:
            best_loss, best = loss, fitted
        if iteration != iterations:
            numerator = (w.astype(np.float64) * p).sum(axis=0)
            denominator = np.square(p.astype(np.float64)).sum(axis=0)
            update = np.maximum(numerator / np.maximum(denominator, 1e-30), 1e-30)
            update = np.clip(
                np.exp2(np.log2(update) - np.median(np.log2(update))), 0.25, 4
            )
            ci = B.expand_bf16(B.bf16_words(update))
    return best
