#pragma once

#include "shifter_quant/cuda/nvfp4_tma_kernel.cuh"
#include "shifter/kernels/cuda/common/cuda/pipeline.cuh"
#include "shifter/kernels/cuda/common/cuda/memory.cuh"
#include "shifter/kernels/cuda/common/cuda/mma.cuh"
#include "shifter/kernels/cuda/common/host/launch.h"
#include "shifter/kernels/cuda/common/numeric/math.h"

#include "shifter/kernels/cuda/linear/kernels/nvfp4/nvfp4_schedule.cuh"
#include "shifter/kernels/cuda/linear/kernels/nvfp4/nvfp4_operands.h"
#include "shifter/kernels/cuda/linear/common/epilogue.cuh"
#include "shifter/kernels/cuda/linear/common/output.cuh"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace shifter_native::ops::detail {

template <class Schedule, class Rows>
Nvfp4A4TmaDescriptors make_nvfp4_a4_tma_descriptors(const Nvfp4A4Operands& p) {
    constexpr int tile      = Schedule::kBlockTokens;
    constexpr int code_rows = Rows::kPaired ? Schedule::kBlockRows / 2 : Schedule::kBlockRows;
    Nvfp4A4TmaDescriptors d{};
    d.a_codes = nvfp4_make_tma_2d(const_cast<std::uint8_t*>(p.x), CU_TENSOR_MAP_DATA_TYPE_UINT8,
                                  p.k / 2, p.tokens, p.k / 2, 64, tile, CU_TENSOR_MAP_SWIZZLE_64B,
                                  "encode activation codes TMA");
    d.b_codes =
        nvfp4_make_tma_2d(const_cast<std::uint8_t*>(p.codes), CU_TENSOR_MAP_DATA_TYPE_UINT8,
                          p.k / 2, p.rows, p.k / 2, 64, code_rows, CU_TENSOR_MAP_SWIZZLE_64B,
                          "encode weight codes TMA", Schedule::kWeightCodePromotion);
    // The quantizer and descriptor agree on both token and group tile dimensions.
    d.a_scales = nvfp4_make_tma_2d(
        const_cast<std::uint8_t*>(p.x_scales), CU_TENSOR_MAP_DATA_TYPE_UINT8, tile,
        static_cast<std::uint64_t>(nvfp4_a4_padded_tokens(p.tokens, Schedule::kScaleLayout) /
                                   tile) *
            (p.k / 256) * 16,
        tile, tile, 16, CU_TENSOR_MAP_SWIZZLE_NONE, "encode activation scales TMA");
    d.b_scales =
        nvfp4_make_tma_2d(const_cast<std::uint8_t*>(p.scales), CU_TENSOR_MAP_DATA_TYPE_UINT8, 16,
                          static_cast<std::uint64_t>(p.rows) * p.k / 256, 16, 16, 64,
                          CU_TENSOR_MAP_SWIZZLE_NONE, "encode weight scales TMA");
    return d;
}

template <class Schedule, class Output, class Epilogue, class Rows = Nvfp4IdentityRows>
void launch_nvfp4_a4_tma_mma(const Nvfp4A4Operands& p, Output output, Epilogue epilogue,
                             cudaStream_t stream, Rows = {}) {
#if !SHIFTER_NATIVE_HAS_TMA || !SHIFTER_NATIVE_HAS_FP8_MMA
    throw std::runtime_error("NVFP4 TMA requires TMA and block-scaled MMA. Select the portable A16 path");
#else

    validate_nvfp4_operands<Schedule>(p);
    static_assert(
        Rows::kContiguous ||
            [] {
                if constexpr (requires { Rows::kWarpPaired; })
                    return Rows::kWarpPaired;
                else
                    return false;
            }(),
        "TMA supports contiguous rows or warp-paired branches");
    if (p.rows % Schedule::kBlockRows || p.k % 256 || (Rows::kPaired && p.rows % 256) ||
        p.scale_layout != Schedule::kScaleLayout)
        throw std::invalid_argument(
            "NVFP4 TMA operands do not match row/K tiles or activation-scale layout");
    const auto aligned = [](const void* v) {
        return reinterpret_cast<std::uintptr_t>(v) % 16 == 0;
    };
    if (!aligned(p.x) || !aligned(p.codes) || !aligned(p.scales) || !aligned(p.x_scales))
        throw std::invalid_argument("NVFP4 TMA operands require 16-byte alignment");
    const auto descriptors = make_nvfp4_a4_tma_descriptors<Schedule, Rows>(p);
    constexpr int bytes    = sizeof(Nvfp4A4TmaSharedStorage<Schedule, Rows, Epilogue>);
    constexpr auto kernel  = nvfp4_a4_tma_kernel<Schedule, Epilogue, Output, Rows>;
    (void)common::prepare_shared<bytes, kernel, true>();
    common::for_each_token_slice(p.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
        const dim3 grid(p.rows / Schedule::kBlockRows,
                        common::div_up(count, Schedule::kBlockTokens));
        kernel<<<grid, Schedule::kThreads, bytes, stream>>>(descriptors, p.alpha, epilogue, output,
                                                            offset + count, p.rows, p.k, offset);
        CUDA_CHECK(cudaGetLastError());
    });

#endif
}
} // namespace shifter_native::ops::detail
