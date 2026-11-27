# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest
import shifter_quant as sq
from shifter_quant import _binding as B


@pytest.mark.parametrize("codec", sq.codecs())
def test_all_operand_states(codec):
    info = B.CODECS[codec][1]
    q = np.tile(
        np.arange(
            -(1 << (info.base_bits - 1)), 1 << (info.base_bits - 1), dtype=np.int16
        ),
        32,
    ).reshape(-1, 32)
    low = -(1 << (info.group_bits - 1)) if info.group_signed else 0
    high = (1 << (info.group_bits - int(info.group_signed))) - 1
    for state in range(low, high + 1):
        r = np.full(
            (len(q), 32 // info.group_size if info.group_bits else 0), state, np.int16
        )
        t = sq.QuantizedTensor.from_codes(q, r, codec)
        oq, orr = t.codes()
        np.testing.assert_array_equal(oq, q)
        np.testing.assert_array_equal(orr, r)
        if info.shift_bits:
            p = np.floor_divide(
                (q.astype(np.int32) * 2**info.append_bits + state % 2**info.append_bits)
                * 2 ** (state // 2**info.append_bits),
                2**info.drop_lsb_bits,
            )
        else:
            p = q.astype(np.int32) * 2**info.append_bits + state
        if info.saturate:
            p = np.clip(p, info.clamp_min, info.clamp_max)
        np.testing.assert_array_equal(t.decode_operands(), p)


@pytest.mark.parametrize("codec", sq.codecs())
def test_fit_repeatability(codec):
    w = np.random.default_rng(2).normal(size=(2, 512)).astype(np.float32)
    a = sq.quantize(w, codec, iterations=1)
    b = sq.quantize(w, codec, iterations=1)
    np.testing.assert_array_equal(a.data, b.data)
    assert np.linalg.norm(a.dequantize() - w) < np.linalg.norm(w) * 0.4


def test_framework_plumbing():
    w = np.arange(64, dtype=np.float32).reshape(2, 32) / 8
    q = sq.quantize(w, rotation=False, iterations=0)
    np.testing.assert_array_equal(np.add(q, 2), q.dequantize() + 2)
    np.testing.assert_array_equal(np.sum(q), np.sum(q.dequantize()))
    c = q.copy()
    c.data[0] ^= 1
    assert not np.array_equal(c.data, q.data)
    assert q.reshape(1, 2, 32).shape == (1, 2, 32)
    with pytest.raises(ValueError):
        q.reshape(4, 16)
    q *= 2
    assert q.signs is None
    with pytest.raises(ValueError):
        sq.QuantizedTensor.from_codes(
            np.full((1, 32), 256), np.zeros((1, 4), int), "sq4-g8-a1s1-v1"
        )
    with pytest.raises(ValueError):
        sq.quantize(np.full((1, 512), np.nan))


def test_rotation_and_rejection():
    x = np.arange(1024, dtype=np.float32).reshape(2, 512) / 1024
    signs = np.where(np.arange(512) % 3, -1, 1)
    z = sq.hadamard(x, signs)
    np.testing.assert_allclose(sq.hadamard(z, signs, inverse=True), x, atol=2e-6)
    q = sq.quantize(x, iterations=0)
    q.signs[0] = 0
    with pytest.raises(ValueError):
        q.dequantize()


def test_shape_metadata_and_buffer_guards():
    q = sq.quantize(np.ones((2, 2, 512), np.float32), iterations=0)
    q.metadata = {"static_clipping": [0.75]}
    copied = q.copy()
    assert copied.shape == q.shape and copied.metadata == q.metadata
    copied.metadata["static_clipping"][0] = 0.5
    assert q.metadata["static_clipping"] == [0.75]
    q.data = q.data.astype(np.int16)
    with pytest.raises(ValueError):
        q.dequantize()


def test_structural_metadata_is_read_only():
    q = sq.quantize(np.ones((2, 512), np.float32), iterations=0, device="cpu")
    for name, value in [("shape", (512, 2)), ("codec", "other"), ("format", None)]:
        with pytest.raises(AttributeError):
            setattr(q, name, value)
    with pytest.raises(ValueError):
        sq.quantize(np.ones((1, 512)), iterations=65, device="cpu")


def test_capability_query_without_device_upload():
    from shifter_quant.cuda import capabilities, available

    result = capabilities(sq.Format.shi(3, 8), 32, 512)
    assert result["supported"] == available()
    if available():
        assert result["a4_passes"] == (1, 2, 3) and result["a8"] and result["a16"]
        sq_result = capabilities(sq.Format.sq(3, 8, 2, 2), 32, 512)
        assert sq_result["supported"] and sq_result["a4_passes"] == ()
    else:
        assert result["reason"]
    invalid = capabilities(sq.Format.sq(3, 8, 2, 2), 32, 513)
    assert not invalid["supported"]


def test_matrix_validation_extreme_scale_fallback():
    f = sq.Format.shi(4, 8)
    q = np.zeros((2, 512), np.int8)
    r = np.zeros((2, 64), np.int8)
    t = sq.QuantizedTensor.from_codes(
        q,
        r,
        f,
        scale_out=np.full(2, np.finfo(np.float32).max / 2),
        scale_in=np.full((1, 512), 2, np.float32),
    )
    t.validate()
    np.testing.assert_array_equal(t.dequantize(), 0)
    t.data[0] = 1
    with pytest.raises(ValueError):
        t.validate()
    t.data[0] = 0
    t.scale_out[0] = 0x7F80
    with pytest.raises(ValueError):
        t.validate()
