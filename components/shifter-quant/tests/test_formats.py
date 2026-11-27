# SPDX-License-Identifier: Apache-2.0
"""Parameterized family conformance, independent of named presets."""

import itertools
import numpy as np
import pytest
import shifter_quant as sq
from shifter_quant import _binding as B
from shifter_quant.cuda import Linear, available

FORMATS = [
    sq.Format.sq(b, g, a, s)
    for b, g, (a, s) in itertools.product(
        range(2, 7),
        (2, 4, 8, 16, 32, 64, 128, 512, 4096),
        ((1, 1), (2, 2), (0, 1), (3, 0), (1, 3)),
    )
]
SHI = [
    sq.Format.shi(b, g, correction_bits=a)
    for b, g, a in itertools.product(
        (2, 3, 4), (2, 4, 8, 16, 32, 64, 128, 512), (1, 2, 3, 4)
    )
]

SHI += [
    sq.Format.shi(b, g, correction_bits=a, signed=False)
    for b, g, a in itertools.product((2, 3, 4), (2, 8, 64), (0, 2, 4))
]


def tensor(f, n=2, k=None):
    k = k or max(512, f.info.block_elements)
    rng = np.random.default_rng(11)
    info = f.info
    q = rng.integers(
        -(1 << (info.base_bits - 1)), 1 << (info.base_bits - 1), (n, k), dtype=np.int8
    )
    lo = -(1 << (info.group_bits - 1)) if info.group_signed else 0
    hi = (1 << (info.group_bits - int(info.group_signed))) - 1
    r = rng.integers(
        lo, hi + 1, (n, k // info.group_size if info.group_bits else 0), dtype=np.int8
    )
    return sq.QuantizedTensor.from_codes(q, r, f)


def reference(t):
    q, r = t.codes()
    f = t._info
    state = (
        np.repeat(r.astype(np.int64), f.group_size, axis=-1)
        if f.group_bits
        else np.zeros_like(q, dtype=np.int64)
    )
    if f.shift_bits:
        p = (
            q.astype(np.int64) * (1 << f.append_bits)
            + (state & ((1 << f.append_bits) - 1))
        ) * (1 << (state >> f.append_bits))
    else:
        p = q.astype(np.int64) * (1 << f.append_bits) + state
    p = np.floor_divide(p, 1 << f.drop_lsb_bits)
    return np.clip(p, f.clamp_min, f.clamp_max) if f.saturate else p


@pytest.mark.parametrize("f", FORMATS + SHI, ids=lambda f: f.name)
def test_parameterized_roundtrip(f):
    t = tensor(f)
    np.testing.assert_array_equal(t.decode_operands(), reference(t))
    assert sq.Format.from_dict(f.as_dict()).selector == f.selector
    assert sq.Format.parse(f.name).selector == f.selector
    q, r = t.codes()
    back = sq.QuantizedTensor.from_codes(q, r, sq.Format.from_dict(f.as_dict()))
    np.testing.assert_array_equal(back.data, t.data)
    assert back._id == t._id
    np.testing.assert_array_equal(back.dequantize(), t.dequantize())


@pytest.mark.parametrize("f", FORMATS[::4] + SHI[::4], ids=lambda f: f.name)
@pytest.mark.skipif(not available(), reason="CUDA unavailable")
def test_generic_a8(f):
    t = tensor(f, n=8)
    k = t.shape[-1]
    x = np.random.default_rng(4).normal(size=(3, k)).astype(np.float32)
    scale = np.abs(x).max(axis=1) / 127
    a = np.clip(np.rint(x / scale[:, None]), -127, 127).astype(np.int32)
    expected = (a @ reference(t).astype(np.int32).T).astype(np.float32) * scale[:, None]
    with Linear(t, activation="a8") as plan:
        np.testing.assert_allclose(plan(x), expected, rtol=5e-5, atol=0.01)


@pytest.mark.parametrize("f", SHI, ids=lambda f: f.name)
@pytest.mark.parametrize("passes", (1, 2, 3))
@pytest.mark.skipif(not available(), reason="CUDA unavailable")
def test_shi_passes(f, passes):
    t = tensor(f, n=128)
    k = t.shape[-1]
    x = np.random.default_rng(7).normal(size=(35, k)).astype(np.float32)
    with Linear(t, activation="a4", passes=passes, implementation="int8") as widened:
        expected = widened(x)
    with Linear(t, activation="a4", passes=passes, implementation="auto") as e0:
        np.testing.assert_allclose(e0(x), expected, rtol=5e-5, atol=0.02)
    assert np.isfinite(expected).all()


@pytest.mark.parametrize("bits,passes,alternate", [(2, 2, 3), (3, 3, 2), (4, 3, 2)])
@pytest.mark.skipif(not available(), reason="CUDA unavailable")
def test_shi_default_a4_passes(bits, passes, alternate):
    weights = tensor(sq.Format.shi(bits, group=8), n=128)
    x = np.random.default_rng(7).normal(size=(17, weights.shape[-1])).astype(np.float32)
    with Linear(weights, activation="a4", implementation="int8") as default:
        actual = default(x)
    with Linear(weights, activation="a4", implementation="int8", passes=passes) as explicit:
        np.testing.assert_array_equal(actual, explicit(x))
    with Linear(weights, activation="a4", implementation="int8", passes=alternate) as override:
        assert not np.array_equal(actual, override(x))


@pytest.mark.parametrize("f", FORMATS[::13] + SHI[::6], ids=lambda f: f.name)
@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_fitter_generic(f, device):
    if device == "cuda" and not available():
        pytest.skip("CUDA unavailable")
    k = max(64, f.info.block_elements)
    w = np.random.default_rng(3).normal(size=(2, k)).astype(np.float32)
    q = sq.quantize(w, f, rotation=False, iterations=0, device=device)
    np.testing.assert_array_equal(q.decode_operands(), reference(q))
    assert np.isfinite(q.dequantize()).all()


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(base_bits=1, group_size=8, append_bits=1),
        dict(base_bits=7, group_size=8, append_bits=1),
        dict(base_bits=4, group_size=3, append_bits=1),
        dict(base_bits=4, group_size=8, append_bits=5),
        dict(base_bits=4, group_size=8, append_bits=1, shift_bits=4),
        dict(base_bits=4, group_size=8, append_bits=1, shift_bits=1, signed=True),
        dict(base_bits=(1 << 32) + 4, group_size=8, append_bits=1),
    ],
)
def test_invalid_format(kwargs):
    with pytest.raises(ValueError):
        sq.Format(**kwargs)


def test_padding():
    t = tensor(sq.Format.sq(3, 64, 1, 1))
    t.data[-1] |= 128
    with pytest.raises(ValueError):
        t.dequantize()


def quant4(z, clip=1):
    scale = np.maximum(np.abs(z).max(axis=-1) / 7 * clip, np.float32(1e-30)).astype(
        np.float32
    )
    return np.clip(np.rint(z / scale[..., None]), -7, 7).astype(np.int32), scale


@pytest.mark.parametrize("bits", (2, 3, 4))
@pytest.mark.parametrize("signed", (True, False))
@pytest.mark.parametrize("passes", (1, 2, 3))
@pytest.mark.skipif(not available(), reason="CUDA unavailable")
def test_shi_scalar_arithmetic(bits, passes, signed):
    f = sq.Format.shi(bits, 8, signed=signed)
    w = tensor(f, n=8)
    k = 512
    g = f.group_size
    x = np.random.default_rng(31).normal(size=(3, k)).astype(np.float32)
    q, r = w.codes()
    q = np.clip(q.astype(np.int32), -7, 7)
    correction_radix = 2 if not signed and f.append_bits == 4 else 1
    r = np.clip(np.rint(r.astype(np.float32) / correction_radix), -7, 7).astype(
        np.int32
    )
    if passes != 3:
        a, sa = quant4(x)
        expected = (1 << f.append_bits) * (a @ q.T).astype(np.float32) * sa[:, None]
        if passes == 2:
            ac, sc = quant4(x.reshape(3, -1, g).sum(axis=-1, dtype=np.float32))
            expected += correction_radix * (ac @ r.T).astype(np.float32) * sc[:, None]
    else:
        radix = 4
        sa = np.abs(x).max(axis=-1) / 29
        grouped = x.reshape(3, -1, g) / sa[:, None, None]
        best = np.full(grouped.shape[:-1], np.inf)
        u = np.zeros(best.shape, np.int32)
        a = np.zeros(grouped.shape, np.int32)
        for state in range(-2, 2):
            candidate = np.clip(np.rint((grouped - state) / radix), -7, 7).astype(
                np.int32
            )
            error = np.sum(
                (grouped - (radix * candidate + state)) ** 2, axis=-1, dtype=np.float32
            )
            better = error < best
            best = np.where(better, error, best)
            u = np.where(better, state, u)
            a = np.where(better[..., None], candidate, a)
        summed = (radix * a.sum(axis=-1) + g * u) * sa[:, None]
        ac, sc = quant4(summed.astype(np.float32))
        sums = q.reshape(8, -1, g).sum(axis=-1).astype(np.float32)
        wsc = np.maximum(np.abs(sums).max(axis=-1) / 7, np.float32(1e-30))
        wsum = np.clip(np.rint(sums / wsc[:, None]), -7, 7).astype(np.int32)
        expected = (
            (1 << f.append_bits)
            * radix
            * (a.reshape(3, k) @ q.T).astype(np.float32)
            * sa[:, None]
        )
        expected += (
            (1 << f.append_bits) * (u @ wsum.T).astype(np.float32) * sa[:, None] * wsc
        )
        expected += correction_radix * (ac @ r.T).astype(np.float32) * sc[:, None]
    with Linear(w, activation="a4", passes=passes, implementation="int8") as plan:
        np.testing.assert_allclose(plan(x), expected, rtol=8e-5, atol=0.003)


@pytest.mark.skipif(not available(), reason="CUDA unavailable")
def test_segmented_prefill_matches_short_tiles():
    # Exercise a complete three-product tile, independent scales and an odd tail.
    rng = np.random.default_rng(237)
    n, k = 256, 1024
    f = sq.Format(2, 8, 4, 0, True, 0)
    base, groups = tensor(f, n=n, k=k).codes()
    weights = sq.QuantizedTensor.from_codes(
        base, groups, f, scale_in=rng.uniform(.5, 2, (2, k)),
        scale_out=rng.uniform(.5, 2, n), signs=rng.choice([-1, 1], k),
        segments=[(0, 128, 1), (128, 256, 0)],
    )
    x = rng.normal(size=(259, k)).astype(np.float32)
    for activation in ("a4", "a8"):
        implementation = "int8" if activation == "a4" else "auto"
        with Linear(weights, activation=activation, implementation=implementation,
                    passes=3, token_tile=17, clipping_factor=.875) as control:
            expected = control(x)
        with Linear(weights, activation=activation, passes=3,
                    token_tile=128, clipping_factor=.875) as candidate:
            np.testing.assert_array_equal(candidate(x), expected)


@pytest.mark.parametrize("codec", [sq.Format(2, 8, 2, 2), sq.Format(2, 8, 4, 0, True)])
@pytest.mark.skipif(not available(), reason="CUDA unavailable")
def test_q2_grouped_a8_decode(codec):
    weights = tensor(codec, n=19, k=1024)
    inputs = np.random.default_rng(29).normal(size=(7, 1024)).astype(np.float32)
    scales = np.maximum(np.abs(inputs).max(axis=1) / 127, 1e-30)
    codes = np.rint(inputs / scales[:, None]).clip(-127, 127).astype(np.int32)
    expected = (codes @ reference(weights).astype(np.int32).T).astype(np.float32) * scales[:, None]
    with Linear(weights, activation="a8") as plan:
        for m in (1, 3, 4, 7):
            np.testing.assert_array_equal(plan(inputs[:m]), expected[:m])


@pytest.mark.parametrize("codec", [sq.Format(2, 8, 2, 2), sq.Format(2, 8, 4, 0, True)])
@pytest.mark.skipif(not available(), reason="CUDA unavailable")
def test_q2_one_token_rotation_matches_batched_decode(codec):
    rng = np.random.default_rng(17)
    k, n = 17408, 19
    q, r = tensor(codec, n=n, k=k).codes()
    weights = sq.QuantizedTensor.from_codes(
        q, r, codec, scale_in=rng.uniform(.5, 2, (1, k)), scale_out=rng.uniform(.5, 2, n),
        signs=rng.choice([-1, 1], k),
    )
    inputs = rng.normal(size=(2, k)).astype(np.float32)
    with Linear(weights, activation="a8", clipping_factor=.875) as plan:
        np.testing.assert_array_equal(plan(inputs[:1]), plan(inputs)[:1])


@pytest.mark.skipif(not available(), reason="CUDA unavailable")
def test_shi2_prefill_matches_widened_products():
    rng = np.random.default_rng(155)
    for k, n, rows in [(2048, 256, 515), (16896, 128, 259)]:
        codec = sq.Format(2, 8, 4, 0, True, 0)
        q, r = tensor(codec, n=n, k=k).codes()
        weights = sq.QuantizedTensor.from_codes(q, r, codec,
            scale_in=rng.uniform(.5, 2, (1, k)), scale_out=rng.uniform(.5, 2, n),
            signs=rng.choice([-1, 1], k))
        x = rng.normal(size=(rows, k)).astype(np.float32)
        with Linear(weights, activation="a4", passes=3, implementation="int8",
                    clipping_factor=.875, token_tile=127) as widened:
            expected = widened(x)
        with Linear(weights, activation="a4", passes=3, token_tile=512,
                    clipping_factor=.875) as plan:
            for m in (1, 7, 16, 64, 128, rows):
                np.testing.assert_array_equal(plan(x[:m]), expected[:m])


@pytest.mark.skipif(not available(), reason="CUDA unavailable")
def test_sq2_g8_a3s1_two_product_carry():
    from shifter_quant.cuda import capabilities

    codec = sq.Format.sq(2, 8, 3, 1)
    # One row for each group state; all four signed base codes occur in each group.
    k = 1024
    q = np.tile(np.arange(-2, 2, dtype=np.int8), (16, k // 4))
    groups = np.tile(np.arange(16, dtype=np.int8)[:, None], (1, k // 8))
    weights = sq.QuantizedTensor.from_codes(q, groups, codec)
    state = groups.astype(np.int32)
    shifted_append = (state & 7) << (state >> 3)
    high = (q.astype(np.int32) * np.repeat(1 << (state >> 3), 8, axis=1)
            + np.repeat(shifted_append >> 3, 8, axis=1))
    low = shifted_append & 7
    np.testing.assert_array_equal(8 * high + np.repeat(low, 8, axis=1), weights.decode_operands())
    support = capabilities(codec, 16, k)
    assert support["a4_passes"] == (2,)
    # Quantize the token and its group sums independently, as in the two-product profile.
    x = np.random.default_rng(4).permutation(np.tile([7, -7, 0, 0, 0, 0, 0, 0], k//8)).astype(np.float32)
    x = x.reshape(1, -1)
    sums = x.reshape(1, -1, 8).sum(-1)
    scale = np.abs(sums).max()/np.float32(7)
    expected = 8*(x @ high.astype(np.float32).T) + (np.rint(sums/scale) @ low.astype(np.float32).T)*scale
    for impl in (["int8", "e0m3"] if support["specialization_eligible"] else ["int8"]):
        with Linear(weights, activation="a4", passes=2, implementation=impl) as plan:
            np.testing.assert_allclose(plan(x), expected, rtol=1e-6, atol=1e-4)


@pytest.mark.skipif(not available(), reason="CUDA unavailable")
def test_sq2_two_product_fused_matches_widened():
    codec = sq.Format.sq(2, 8, 3, 1)
    rng = np.random.default_rng(25)
    k, n = 17408, 128
    q, groups = tensor(codec, n=n, k=k).codes()
    w = sq.QuantizedTensor.from_codes(q, groups, codec, signs=rng.choice([-1, 1], k))
    x = rng.normal(size=(129, k)).astype(np.float32)
    with Linear(w, activation="a4", passes=2, implementation="int8", clipping_factor=.875) as ref:
        expected = ref(x)
    with Linear(w, activation="a4", passes=2, token_tile=128, clipping_factor=.875) as plan:
        np.testing.assert_allclose(plan(x), expected, rtol=3e-6, atol=2e-3)
