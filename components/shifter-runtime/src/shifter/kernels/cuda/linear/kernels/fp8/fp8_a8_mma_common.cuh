#pragma once

#include "shifter_quant/cuda/tma_layout.cuh"
#include "shifter/kernels/cuda/common/cuda/memory.cuh"
#include "shifter/kernels/cuda/common/cuda/mma.cuh"
#include "shifter/kernels/cuda/common/numeric/convert.cuh"
#include "shifter/kernels/cuda/common/quant/fp8.cuh"

#include "shifter/kernels/cuda/linear/common/output.cuh"
#include "shifter/kernels/cuda/linear/kernels/fp8/fp8_schedule.cuh"

namespace shifter_native::ops::detail {

// Epilogues may consume adjacent aligned rows together; the scalar contract remains valid.
template <class Schedule>
__device__ __forceinline__ void
fp8_mma_compute_stage(const std::uint8_t* activation_stage, const std::uint8_t* weight_stage,
                      float (&accumulators)[Schedule::kMmaTokens][Schedule::kMmaRows][4], int warp,
                      int lane) {
    constexpr int BK        = Schedule::kBlockK;
    const int warp_token    = warp / Schedule::kWarpsRows;
    const int warp_row      = warp % Schedule::kWarpsRows;
#if !SHIFTER_NATIVE_HAS_FP8_MMA
    // Preserve materialized E4M3 activation and weight codes. Exact widening changes
    // the tensor-core instruction, not the model's activation quantization policy.
    const int group = lane >> 2, pair = 2 * (lane & 3);
    auto load_pair = [&](const std::uint8_t* stage, int row, int column) {
        const int address = row * BK + fp8_mma_shared_byte<Schedule>(row, column);
        const unsigned packed = unsigned(stage[address]) | (unsigned(stage[address + 1]) << 8);
        return common::fp8_e4m3x2_to_bf16x2_bits(packed);
    };
#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
#pragma unroll
        for (int mt = 0; mt < Schedule::kMmaTokens; ++mt) {
            const int ar = warp_token * Schedule::kWarpTokens + mt * 16 + group;
            const unsigned a0 = load_pair(activation_stage, ar, kk + pair);
            const unsigned a1 = load_pair(activation_stage, ar + 8, kk + pair);
            const unsigned a2 = load_pair(activation_stage, ar, kk + pair + 8);
            const unsigned a3 = load_pair(activation_stage, ar + 8, kk + pair + 8);
#pragma unroll
            for (int mr = 0; mr < Schedule::kMmaRows; ++mr) {
                const int br = warp_row * Schedule::kWarpRows + mr * 8 + group;
                const unsigned b0 = load_pair(weight_stage, br, kk + pair);
                const unsigned b1 = load_pair(weight_stage, br, kk + pair + 8);
                common::mma_bf16(accumulators[mt][mr][0], accumulators[mt][mr][1],
                                 accumulators[mt][mr][2], accumulators[mt][mr][3],
                                 a0, a1, a2, a3, b0, b1);
            }
        }
    }
#else
    const int a_matrix      = lane >> 3;
    const int a_row_offset  = (lane & 7) + ((a_matrix & 1) << 3);
    const int a_column_byte = (a_matrix >> 1) * 16;
    const int b_row_offset  = lane & 7;
    const int b_column_byte = ((lane >> 3) & 1) * 16;
    auto load_fragments     = [&](int k_step, unsigned(&a_fragments)[Schedule::kMmaTokens][4],
                              unsigned(&b_fragments)[Schedule::kMmaRows][2]) {
#pragma unroll
        for (int mma_token = 0; mma_token < Schedule::kMmaTokens; ++mma_token) {
            const int row = warp_token * Schedule::kWarpTokens + mma_token * 16 + a_row_offset;
            const int logical_byte  = k_step * 32 + a_column_byte;
            const int physical_byte = fp8_mma_shared_byte<Schedule>(row, logical_byte);
            common::ldmatrix_x4(a_fragments[mma_token][0], a_fragments[mma_token][1],
                                a_fragments[mma_token][2], a_fragments[mma_token][3],
                                common::smem_addr(activation_stage + row * BK + physical_byte));
        }
#pragma unroll
        for (int mma_row = 0; mma_row < Schedule::kMmaRows; ++mma_row) {
            const int row           = warp_row * Schedule::kWarpRows + mma_row * 8 + b_row_offset;
            const int logical_byte  = k_step * 32 + b_column_byte;
            const int physical_byte = fp8_mma_shared_byte<Schedule>(row, logical_byte);
            common::ldmatrix_x2(b_fragments[mma_row][0], b_fragments[mma_row][1],
                                common::smem_addr(weight_stage + row * BK + physical_byte));
        }
    };

    if constexpr (Schedule::kFragmentPipeline == Fp8MmaFragmentPipeline::PingPong) {
        unsigned a_fragments[2][Schedule::kMmaTokens][4];
        unsigned b_fragments[2][Schedule::kMmaRows][2];
        load_fragments(0, a_fragments[0], b_fragments[0]);
#pragma unroll
        for (int k_step = 0; k_step < Schedule::kMmaK; ++k_step) {
            const int slot = k_step & 1;
            if (k_step + 1 < Schedule::kMmaK) {
                load_fragments(k_step + 1, a_fragments[slot ^ 1], b_fragments[slot ^ 1]);
            }
#pragma unroll
            for (int mma_token = 0; mma_token < Schedule::kMmaTokens; ++mma_token) {
#pragma unroll
                for (int mma_row = 0; mma_row < Schedule::kMmaRows; ++mma_row) {
                    common::mma_fp8_e4m3(
                        accumulators[mma_token][mma_row][0], accumulators[mma_token][mma_row][1],
                        accumulators[mma_token][mma_row][2], accumulators[mma_token][mma_row][3],
                        a_fragments[slot][mma_token][0], a_fragments[slot][mma_token][1],
                        a_fragments[slot][mma_token][2], a_fragments[slot][mma_token][3],
                        b_fragments[slot][mma_row][0], b_fragments[slot][mma_row][1]);
                }
            }
        }
    } else {
        unsigned a_fragments[Schedule::kMmaTokens][4];
        unsigned b_fragments[Schedule::kMmaRows][2];
#pragma unroll
        for (int k_step = 0; k_step < Schedule::kMmaK; ++k_step) {
            load_fragments(k_step, a_fragments, b_fragments);
#pragma unroll
            for (int mma_token = 0; mma_token < Schedule::kMmaTokens; ++mma_token) {
#pragma unroll
                for (int mma_row = 0; mma_row < Schedule::kMmaRows; ++mma_row) {
                    common::mma_fp8_e4m3(
                        accumulators[mma_token][mma_row][0], accumulators[mma_token][mma_row][1],
                        accumulators[mma_token][mma_row][2], accumulators[mma_token][mma_row][3],
                        a_fragments[mma_token][0], a_fragments[mma_token][1],
                        a_fragments[mma_token][2], a_fragments[mma_token][3],
                        b_fragments[mma_row][0], b_fragments[mma_row][1]);
                }
            }
        }
    }
#endif
}

template <class Schedule, bool FullTokens, class Epilogue, class Output, class RowPolicy>
__device__ __forceinline__ void
fp8_finish_mma_tile(Output output, Epilogue epilogue, RowPolicy row_policy,
                    unsigned char* shared_raw,
                    float (&accumulators)[Schedule::kMmaTokens][Schedule::kMmaRows][4],
                    const float* activation_scales, const __nv_bfloat16* weight_scales,
                    int row_begin, int token_begin, int rows, int tokens, int warp, int lane) {
    constexpr bool PairRows = RowPolicy::kPaired;
    constexpr int BM = Schedule::kBlockTokens, BN = Schedule::kBlockRows;
    constexpr int producers = [] {
        if constexpr (requires { Schedule::kProducerThreads; })
            return Schedule::kProducerThreads;
        else
            return 0;
    }();
    constexpr int THREADS     = Schedule::kThreads - producers;
    const int tid             = warp * 32 + lane;
    const int warp_token      = warp / Schedule::kWarpsRows;
    const int warp_row        = warp % Schedule::kWarpsRows;
    constexpr bool collective = requires {
        epilogue.template finish_tile<Schedule, FullTokens>(output, shared_raw, accumulators,
                                                            row_begin, token_begin, rows, tokens);
    };
    static_assert(!PairRows || collective, "paired rows require a collective epilogue");
    const int accumulator_token = lane >> 2;
    const int accumulator_row   = 2 * (lane & 3);
    constexpr int output_stride = BN + 8;
    auto* shared_output         = reinterpret_cast<__nv_bfloat16*>(shared_raw);
#pragma unroll
    for (int mma_token = 0; mma_token < Schedule::kMmaTokens; ++mma_token) {
        const int token0 =
            token_begin + warp_token * Schedule::kWarpTokens + mma_token * 16 + accumulator_token;
        const int token1 = token0 + 8;
        const float activation_scale0 =
            (FullTokens || token0 < tokens) ? __ldg(activation_scales + token0) : 0.0F;
        const float activation_scale1 =
            (FullTokens || token1 < tokens) ? __ldg(activation_scales + token1) : 0.0F;
#pragma unroll
        for (int mma_row = 0; mma_row < Schedule::kMmaRows; ++mma_row) {
            const int local_row0  = warp_row * Schedule::kWarpRows + mma_row * 8 + accumulator_row;
            const int parent_row0 = row_policy.weight_row(row_begin, local_row0, rows);
            const int parent_row1 = row_policy.weight_row(row_begin, local_row0 + 1, rows);
            const float2 weight_scale = [&] {
                if constexpr (requires { RowPolicy::kContiguousPairs; }) {
                    if constexpr (RowPolicy::kContiguousPairs)
                        return common::bf16x2_bits_to_float2(
                            common::load_ldg<std::uint32_t>(weight_scales + parent_row0));
                }
                return make_float2(__bfloat162float(weight_scales[parent_row0]),
                                   __bfloat162float(weight_scales[parent_row1]));
            }();
            float value00 =
                accumulators[mma_token][mma_row][0] * activation_scale0 * weight_scale.x;
            float value01 =
                accumulators[mma_token][mma_row][1] * activation_scale0 * weight_scale.y;
            float value10 =
                accumulators[mma_token][mma_row][2] * activation_scale1 * weight_scale.x;
            float value11 =
                accumulators[mma_token][mma_row][3] * activation_scale1 * weight_scale.y;
            if constexpr (collective) {
                accumulators[mma_token][mma_row][0] = value00;
                accumulators[mma_token][mma_row][1] = value01;
                accumulators[mma_token][mma_row][2] = value10;
                accumulators[mma_token][mma_row][3] = value11;
            } else {
                if (FullTokens || token0 < tokens) {
                    const float2 value = fp8_apply_row_pair(epilogue, parent_row0, parent_row1,
                                                            token0, make_float2(value00, value01));
                    value00            = value.x;
                    value01            = value.y;
                }
                if (FullTokens || token1 < tokens) {
                    const float2 value = fp8_apply_row_pair(epilogue, parent_row0, parent_row1,
                                                            token1, make_float2(value10, value11));
                    value10            = value.x;
                    value11            = value.y;
                }
                auto* destination0 = reinterpret_cast<__nv_bfloat162*>(
                    shared_output + (token0 - token_begin) * output_stride + local_row0);
                auto* destination1 = reinterpret_cast<__nv_bfloat162*>(
                    shared_output + (token1 - token_begin) * output_stride + local_row0);
                *destination0 = __floats2bfloat162_rn(value00, value01);
                *destination1 = __floats2bfloat162_rn(value10, value11);
            }
        }
    }
    __syncthreads();

    if constexpr (collective) {
        epilogue.template finish_tile<Schedule, FullTokens>(output, shared_raw, accumulators,
                                                            row_begin, token_begin, rows, tokens);
    } else {
        constexpr int stored_rows       = PairRows ? BN / 2 : BN;
        constexpr int vectors_per_token = stored_rows / 8;
        constexpr int output_vectors    = BM * vectors_per_token;
        for (int task = tid; task < output_vectors; task += THREADS) {
            const int token_local = task / vectors_per_token;
            const int row_vector  = task - token_local * vectors_per_token;
            const int token       = token_begin + token_local;
            if constexpr (FullTokens) {
                const uint4 values = common::load_vec<uint4>(
                    shared_output + token_local * output_stride + row_vector * 8);
                linear_store_bf16_vector(output, row_begin + row_vector * 8, token, values);
            } else if (token < tokens) {
                const uint4 values = common::load_vec<uint4>(
                    shared_output + token_local * output_stride + row_vector * 8);
                linear_store_bf16_vector(output, row_begin + row_vector * 8, token, values);
            }
        }
    }
}

} // namespace shifter_native::ops::detail
