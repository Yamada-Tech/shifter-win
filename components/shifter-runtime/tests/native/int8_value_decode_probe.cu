// SPDX-License-Identifier: Apache-2.0
#include "shifter/kernels/cuda/common/quant/integer.cuh"
#include "shifter/kernels/cuda/common/host/launch.h"
#include <pybind11/pybind11.h>
#include "shifter/kernels/cuda/softmax_attention/kernels/causal/int8/vector_warp_mma.cuh"

namespace {
// Independent scalar conversions are the numerical oracle. Cover every signed
// byte and every nonnegative finite represented FP16 multiplier, including
// zero, subnormal, overflowed products and signed-zero results.
__global__ void compare_all(unsigned* mismatch_count) {
    const unsigned at = blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= 31744U * 32U) return;
    const auto scale = __ushort_as_half(static_cast<unsigned short>(at / 32));
    alignas(8) std::int8_t codes[8];
    unsigned expected[4];
#pragma unroll
    for (int i = 0; i < 8; ++i)
        codes[i] = static_cast<std::int8_t>(int((at % 32) * 8) + i - 128);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __half2 pair = __floats2half2_rn(float(codes[2*i]), float(codes[2*i+1]));
        const __half2 result = __hmul2(pair, __halves2half2(scale, scale));
        expected[i] = shifter_native::ops::common::load_vec<unsigned>(&result);
    }
    const int4 actual = shifter_native::ops::common::int8_dequant_f16x8(codes, scale);
    if (unsigned(actual.x) != expected[0] || unsigned(actual.y) != expected[1] ||
        unsigned(actual.z) != expected[2] || unsigned(actual.w) != expected[3])
        atomicAdd(mismatch_count, 1U);
}

__global__ void check_rescale_identity(unsigned* mismatch_count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 65536) return;
    const float previous = float(i % 4096 - 2048) * .03125f;
    const float scale = .09016843885f + float(i / 4096) * .001f;
    using shifter_native::ops::detail::int8_vector_softmax_rescale;
    const float same = int8_vector_softmax_rescale(previous, previous, scale);
    const float empty = int8_vector_softmax_rescale(-CUDART_INF_F, previous, scale);
    const float changed = int8_vector_softmax_rescale(previous, previous + 1.f, scale);
    if (same != 1.f || empty != 0.f || !isfinite(changed) || changed < 0.f || changed > 1.f)
        atomicAdd(mismatch_count, 1U);
}

unsigned mismatches() {
    unsigned* device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(unsigned)));
    try {
        CUDA_CHECK(cudaMemset(device, 0, sizeof(unsigned)));
        compare_all<<<(31744 * 32 + 255) / 256, 256>>>(device);
        check_rescale_identity<<<65536 / 256, 256>>>(device);
        CUDA_CHECK(cudaGetLastError());
        unsigned result = 0;
        CUDA_CHECK(cudaMemcpy(&result, device, sizeof(unsigned), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(device));
        return result;
    } catch (...) {
        cudaFree(device);
        throw;
    }
}
}

PYBIND11_MODULE(_int8_value_decode_probe, m) { m.def("mismatches", &mismatches); }
