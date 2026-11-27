// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_bf16.h>
#include <cstdint>

namespace shifter_native::ops::detail {
struct PquantOperands {
    const __nv_bfloat16* x;
    const float* rotated;
    const unsigned char* codes;
    const unsigned char* high;
    const __nv_bfloat16* scales;
    int rows, k, tokens;
    const __nv_bfloat16 *correction_scales=nullptr,*offsets=nullptr;
    bool wide_correction=false;
    bool compact_output_scales=false;
    bool balanced_tiled=false;
};

template<bool AllowCompact = false>
__device__ __forceinline__ const __nv_bfloat16* pquant_output_scales(PquantOperands p, int row) {
    if constexpr (AllowCompact) {
        if (p.compact_output_scales) return p.scales + row;
    }
    return p.scales + std::int64_t(row / 128) * (128 + p.k) + row % 128;
}
}
