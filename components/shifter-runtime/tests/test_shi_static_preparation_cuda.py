"""Check folded SHI4 preparation against an independent NumPy reference."""
import ctypes
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest


@pytest.fixture(scope="module")
def preparation(tmp_path_factory, quant_cuda_sdk):
    native = pytest.importorskip("shifter._cuda")
    device = native.device_capabilities(0)
    if not device["compatible"] or device["compiled_architecture"] not in ("120a", "120a-real"):
        pytest.skip("requires the SM120a E0M3 build")
    compiler = shutil.which("nvcc")
    if not compiler:
        pytest.skip("nvcc required for native CUDA probe")
    source = Path(__file__).parent / "native" / "folded_a4_prepare_probe.cu"
    library = tmp_path_factory.mktemp("folded-a4-prep") / "probe.so"
    subprocess.run([compiler, "-O3", "-std=c++20", "-arch=sm_120a", "-shared",
                    "-Xcompiler=-fPIC", "-I" + str(quant_cuda_sdk), str(source),
                    "-o", str(library)], check=True, capture_output=True)
    launch = ctypes.CDLL(str(library)).folded_prepare
    pointer = ctypes.c_void_p
    launch.argtypes = [ctypes.c_int] * 3 + [pointer] * 4 + [ctypes.c_float] * 2 + [pointer] * 3
    return launch


def to_bf16(values):
    words = np.asarray(values, dtype=np.float32).view(np.uint32)
    return ((words + 0x7fff + ((words >> 16) & 1)) >> 16).astype(np.uint16)


def from_bf16(values):
    return (values.astype(np.uint32) << 16).view(np.float32)


def operands(tokens, columns):
    rng = np.random.default_rng(818)
    inputs = rng.normal(size=(tokens, columns)).astype(np.float32)
    inputs[:, 0] *= 16
    inputs[0, :] = 0
    signs = rng.choice([-1, 1], size=columns)
    c0 = rng.uniform(.25, 1.5, size=columns)
    c1 = rng.uniform(.25, 1.5, size=columns)
    return tuple(to_bf16(value) for value in (inputs, signs, c0, c1))


def h512(x, signs):
    values = from_bf16(x) * from_bf16(signs)
    for stride in (1, 2, 4, 8, 16, 32, 64, 128, 256):
        pair = values.reshape(*x.shape[:-1], -1, 2, stride)
        low, high = pair[..., 0, :].copy(), pair[..., 1, :].copy()
        pair[..., 0, :], pair[..., 1, :] = low + high, low - high
    return values * np.float32(512 ** -.5)


def pack(codes):
    nibbles = (np.abs(codes) | ((codes < 0) << 3)).astype(np.uint8)
    return nibbles[:, ::2] | (nibbles[:, 1::2] << 4)


def reference(rotated, channel, clip, dynamic):
    values = rotated * from_bf16(channel)
    peak = np.abs(values).max(axis=1)
    factors = np.array([.5, .625, .75, .875, 1] if dynamic else [clip], dtype=np.float32)
    reciprocal = np.float32(1 / 7)
    candidates = np.maximum(peak[:, None] * factors * reciprocal, np.float32(1e-30))
    errors = []
    for step in candidates.T:
        codes = np.rint(values / step[:, None]).clip(-7, 7)
        errors.append(np.square(values - codes * step[:, None]).sum(axis=1))
    choice = np.stack(errors, axis=1).argmin(axis=1)
    step = candidates[np.arange(len(values)), choice]
    codes = np.rint(values / step[:, None]).clip(-7, 7).astype(np.int32)
    group = 4 if dynamic else 8
    group_values = codes.reshape(len(values), -1, group).sum(axis=2).astype(np.float32) * step[:, None]
    group_step = np.maximum(np.abs(group_values).max(axis=1) * reciprocal, np.float32(1e-30))
    corrections = np.rint(group_values / group_step[:, None]).clip(-7, 7).astype(np.int32)
    correction_bytes = pack(corrections)
    padding = (-corrections.shape[1] % 256) // 2
    packed = np.concatenate((pack(codes), np.pad(correction_bytes, ((0, 0), (0, padding)))), axis=1)
    return (packed, np.stack((step * (4 if dynamic else 16), group_step)), factors[choice],
            group_values / group_step[:, None])


def unpack(packed):
    low, high = packed & 15, packed >> 4
    codes = np.stack((low, high), axis=-1).reshape(len(packed), -1).astype(np.int8)
    return np.where(codes & 8, -(codes & 7), codes)


@pytest.mark.parametrize("tokens", [3, 17, 65])
@pytest.mark.parametrize("columns,mode", [(5120, 0), (17408, 0), (5120, 1), (5120, 2),
                                         (5120, 3), (17408, 3), (5120, 4)])
def test_folded_preparation_codes_scales_and_clip(preparation, tokens, columns, mode):
    x, signs, channel0, channel1 = operands(tokens, columns)
    dynamic = mode >= 3
    group = 4 if dynamic else 8
    stride = (columns + ((columns // group + 255) // 256) * 256) // 2
    domains = 2 if mode in (1, 2, 4) else 1
    packed = np.empty((domains, tokens, stride), dtype=np.uint8)
    scales = np.empty((domains, 2, tokens), dtype=np.float32)
    clips = np.empty(tokens, dtype=np.float32)
    clip0, clip1 = .625, .8125
    assert preparation(columns, tokens, mode, x.ctypes.data, signs.ctypes.data,
                       channel0.ctypes.data, channel1.ctypes.data, clip0, clip1,
                       packed.ctypes.data, scales.ctypes.data, clips.ctypes.data) == 0
    rotated = h512(x, signs)
    for domain, (channel, clip) in enumerate(((channel0, clip0), (channel1, clip1))[:domains]):
        expected_codes, expected_scales, expected_clips, ratios = reference(
            rotated, channel, clip, dynamic)
        np.testing.assert_array_equal(scales[domain], expected_scales)
        if dynamic:
            # The dynamic path uses CUDA's approximate divide. At a half-integer
            # correction threshold it can choose the adjacent code to FP32 division.
            split = columns // 2
            np.testing.assert_array_equal(packed[domain, :, :split], expected_codes[:, :split])
            actual = unpack(packed[domain, :, split:])
            expected = unpack(expected_codes[:, split:])
            changed = actual != expected
            np.testing.assert_array_equal(np.abs(actual[changed] - expected[changed]), 1)
            np.testing.assert_allclose(ratios[changed],
                                       (actual[changed] + expected[changed]) * .5,
                                       rtol=0, atol=1e-6)
        else:
            np.testing.assert_array_equal(packed[domain], expected_codes)
    np.testing.assert_array_equal(clips, expected_clips)
