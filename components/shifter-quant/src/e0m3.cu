// SPDX-License-Identifier: Apache-2.0
#include "e0m3_internal.cuh"
#include <cstdint>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>
#include <type_traits>
// One warp computes a 16x8 tile. Packed operands are sign/magnitude integers
// in [-7,7]. This translation unit is specialized after SASS verification.
template <bool SplitK>
__device__ __forceinline__ void warp_product(const unsigned char *a, const unsigned char *b, int m,
                                             int n, int k, int mr, int nr, float4 &c) {
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    float &c0 = c.x, &c1 = c.y, &c2 = c.z, &c3 = c.w;
    for (int begin = SplitK ? warp * 64 : 0; begin < k; begin += SplitK ? 8 * 64 : 64) {
        unsigned av[4] = {}, bv[2] = {};
        for (int r = 0; r < 4; ++r) {
            int row = mr + lane / 4 + ((r & 1) ? 8 : 0),
                col = begin + (lane % 4) * 8 + (r >= 2 ? 32 : 0);
            if (row < m && col < k)
                av[r] = *reinterpret_cast<const unsigned *>(a + size_t(row) * k / 2 + col / 2);
        }
        for (int r = 0; r < 2; ++r) {
            int row = nr + lane / 4, col = begin + (lane % 4) * 8 + r * 32;
            if (row < n && col < k)
                bv[r] = *reinterpret_cast<const unsigned *>(b + size_t(row) * k / 2 + col / 2);
        }
        unsigned scales = 0x38383838u;
        unsigned short zero = 0;
        asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col."
                     "f32.e2m1.e2m1.f32.ue4m3 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, "
                     "{%13}, {%14,%15};"
                     : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                     : "r"(av[0]), "r"(av[1]), "r"(av[2]), "r"(av[3]), "r"(bv[0]), "r"(bv[1]),
                       "r"(scales), "h"(zero), "h"(zero), "r"(scales), "h"(zero), "h"(zero));
    }
}
template <bool SplitK = false>
__global__ void gemm(const unsigned char *a, const unsigned char *b, float *out, int m, int n,
                     int k) {
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int mr = blockIdx.y * 16, nr = SplitK ? blockIdx.x * 8 : blockIdx.x * 32 + warp * 8;
    float4 c = {};
    warp_product<SplitK>(a, b, m, n, k, mr, nr, c);
    float &c0 = c.x, &c1 = c.y, &c2 = c.z, &c3 = c.w;
    if constexpr (SplitK) {
        __shared__ float4 partial[8][32];
        partial[warp][lane] = make_float4(c0, c1, c2, c3);
        __syncthreads();
        if (warp)
            return;
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            float4 v = partial[w][lane];
            c0 += v.x;
            c1 += v.y;
            c2 += v.z;
            c3 += v.w;
        }
    }
    int row = mr + lane / 4, col = nr + (lane % 4) * 2;
    if (row < m && col < n)
        out[size_t(row) * n + col] = c0;
    if (row < m && col + 1 < n)
        out[size_t(row) * n + col + 1] = c1;
    if (row + 8 < m && col < n)
        out[size_t(row + 8) * n + col] = c2;
    if (row + 8 < m && col + 1 < n)
        out[size_t(row + 8) * n + col + 1] = c3;
}
__global__ void gemm_tiled(const unsigned char *a, const unsigned char *b, float *out, int m, int n,
                           int k) {
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, mr = blockIdx.y * 32,
        nr = blockIdx.x * 128 + warp * 32;
    float accum[2][4][4] = {};
    for (int begin = 0; begin < k; begin += 64) {
        unsigned av[2][4] = {}, bv[4][2] = {};
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                int row = mr + mt * 16 + lane / 4 + ((r & 1) ? 8 : 0),
                    col = begin + (lane % 4) * 8 + (r >= 2 ? 32 : 0);
                if (row < m && col < k)
                    av[mt][r] =
                        *reinterpret_cast<const unsigned *>(a + size_t(row) * k / 2 + col / 2);
            }
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                int row = nr + nt * 8 + lane / 4, col = begin + (lane % 4) * 8 + r * 32;
                if (row < n && col < k)
                    bv[nt][r] =
                        *reinterpret_cast<const unsigned *>(b + size_t(row) * k / 2 + col / 2);
            }
        }
        unsigned scales = 0x38383838u;
        unsigned short zero = 0;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                auto *c = accum[mt][nt];
                asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64."
                             "row.col.f32.e2m1.e2m1.f32.ue4m3 "
                             "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, "
                             "{%11,%12}, {%13}, {%14,%15};"
                             : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                             : "r"(av[mt][0]), "r"(av[mt][1]), "r"(av[mt][2]), "r"(av[mt][3]),
                               "r"(bv[nt][0]), "r"(bv[nt][1]), "r"(scales), "h"(zero), "h"(zero),
                               "r"(scales), "h"(zero), "h"(zero));
            }
        }
    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int row = mr + mt * 16 + lane / 4, col = nr + nt * 8 + (lane % 4) * 2;
            auto *c = accum[mt][nt];
            if (row < m && col < n)
                out[size_t(row) * n + col] = c[0];
            if (row < m && col + 1 < n)
                out[size_t(row) * n + col + 1] = c[1];
            if (row + 8 < m && col < n)
                out[size_t(row + 8) * n + col] = c[2];
            if (row + 8 < m && col + 1 < n)
                out[size_t(row + 8) * n + col + 1] = c[3];
        }
    }
}
// Stage packed rows in shared memory so all warps in a CTA reuse the same global loads.
template <int M, int N, int Threads>
__device__ __forceinline__ void stage_rows(uint4 *tile, const unsigned char *a,
                                           const unsigned char *b, int k, int begin) {
#pragma unroll
    for (int i = threadIdx.x; i < (M + N) * 4; i += Threads) {
        int row = i / 4, chunk = i % 4;
        const unsigned char *source =
            row < M ? a + size_t(row) * (k / 2) : b + size_t(row - M) * (k / 2);
        unsigned dest = __cvta_generic_to_shared(tile + row * 4 + (chunk ^ ((row / 2) & 3)));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dest),
                     "l"(source + begin / 2 + chunk * 16)
                     : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int M, int WM, int WN>
__device__ __forceinline__ void consume_tile(uint4 *tile, int wm, int wn,
                                             float (&acc)[WM / 16][WN / 8][4]) {
    int lane = threadIdx.x % 32;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        unsigned av[WM / 16][4], bv[WN / 8][2];
#pragma unroll
        for (int i = 0; i < WM / 16; ++i) {
            int r = wm + i * 16 + lane % 16;
            unsigned addr =
                __cvta_generic_to_shared(tile + 4 * r + ((half * 2 + lane / 16) ^ ((r / 2) & 3)));
            asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                : "=r"(av[i][0]), "=r"(av[i][1]), "=r"(av[i][2]), "=r"(av[i][3])
                : "r"(addr));
        }
#pragma unroll
        for (int j = 0; j < WN / 8; ++j) {
            int r = M + wn + j * 8 + lane % 8;
            unsigned addr = __cvta_generic_to_shared(tile + 4 * r +
                                                     ((half * 2 + (lane / 8) % 2) ^ ((r / 2) & 3)));
            asm("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                : "=r"(bv[j][0]), "=r"(bv[j][1])
                : "r"(addr));
        }
#pragma unroll
        for (int i = 0; i < WM / 16; ++i)
#pragma unroll
            for (int j = 0; j < WN / 8; ++j) {
                float *c = acc[i][j];
                unsigned scale = 0x38383838u;
                unsigned short zero = 0;
                asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X."
                             "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                             "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,"
                             "%12},{%10},{%11,%12};"
                             : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                             : "r"(av[i][0]), "r"(av[i][1]), "r"(av[i][2]), "r"(av[i][3]),
                               "r"(bv[j][0]), "r"(bv[j][1]), "r"(scale), "h"(zero), "h"(zero));
            }
    }
}

template <int M, int N, int WM, int WN, bool Triple = false>
__global__ void gemm_pipeline(const unsigned char *a, const unsigned char *b, float *out, int n,
                              int k, TripleOperands operands = {}) {
    constexpr int threads = 32 * (M / WM) * (N / WN);
    __shared__ uint4 storage[2][(M + N) * 4];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int row0 = blockIdx.y * M, col0 = blockIdx.x * N;

    int wm = (warp / (N / WN)) * WM, wn = (warp % (N / WN)) * WN;
    float result[WM / 16][WN / 8][4];
    for (int phase = 0; phase < (Triple ? 3 : 1); ++phase) {
        if constexpr (Triple) {
            k = phase ? operands.group_k : operands.full_k;
            a = operands.activation[phase];
            b = operands.weight[phase];
        }
        a += size_t(row0) * (k / 2);
        b += size_t(col0) * (k / 2);
        float acc[WM / 16][WN / 8][4] = {};
        stage_rows<M, N, threads>(storage[0], a, b, k, 0);
        for (int begin = 0; begin < k; begin += 128) {
            int stage = (begin / 128) & 1;
            if (begin + 128 < k) {
                stage_rows<M, N, threads>(storage[1 - stage], a, b, k, begin + 128);
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;" ::: "memory");
            }
            __syncthreads();
            consume_tile<M, WM, WN>(storage[stage], wm, wn, acc);
            __syncthreads();
        }
#pragma unroll
        for (int i = 0; i < WM / 16; ++i)
#pragma unroll
            for (int j = 0; j < WN / 8; ++j) {
                int row = row0 + wm + 16 * i + lane / 4, col = col0 + wn + 8 * j + 2 * (lane % 4);
                float *c = acc[i][j];
                if constexpr (Triple) {
#pragma unroll
                    for (int v = 0; v < 4; ++v) {
                        int token = row + (v / 2) * 8, channel = col + v % 2;
                        float &y = result[i][j][v];
                        if (!phase)
                            y = operands.weight_radix * operands.activation_radix * c[v] *
                                operands.base_scale[token];
                        else if (phase == 1)
                            y +=
                                operands.correction_radix * c[v] * operands.correction_scale[token];
                        else {
                            y += operands.weight_radix * c[v] * operands.base_scale[token] *
                                 operands.weight_sum_scale[channel];
                            out[size_t(token) * operands.output_stride + channel] =
                                y * operands.output_scale[channel];
                        }
                    }
                } else {
                    float *dst = out + size_t(row) * n + col;
                    *reinterpret_cast<float2 *>(dst) = make_float2(c[0], c[1]);
                    *reinterpret_cast<float2 *>(dst + 8 * n) = make_float2(c[2], c[3]);
                }
            }
    }
}

extern "C" int shq_e0m3_gemm(const unsigned char *a, const unsigned char *b, float *out, int m,
                             int n, int k, void *stream) {
    if (k % 64 || !m || !n)
        return 1;
    if (m % 64 == 0 && n % 128 == 0 && k % 128 == 0)
        gemm_pipeline<64, 128, 32, 64>
            <<<dim3(n / 128, m / 64), 128, 0, (cudaStream_t)stream>>>(a, b, out, n, k);
    else if (m >= 32 && n >= 128 && !(m == 32 && k >= 1024))
        gemm_tiled<<<dim3((n + 127) / 128, (m + 31) / 32), 128, 0, (cudaStream_t)stream>>>(
            a, b, out, m, n, k);
    else if (m <= 32 && k >= 1024 && n >= 128)
        gemm<true><<<dim3((n + 7) / 8, (m + 15) / 16), 256, 0, (cudaStream_t)stream>>>(a, b, out, m,
                                                                                       n, k);
    else
        gemm<false><<<dim3((n + 31) / 32, (m + 15) / 16), 128, 0, (cudaStream_t)stream>>>(a, b, out,
                                                                                          m, n, k);
    return cudaGetLastError() != cudaSuccess;
}

// As in the inference kernel, one producer warp issues 2D transfers into a ring.
// The consumer warps release each stage together before the producer reuses it.
struct TensorMaps {
    CUtensorMap a[3], b[3];
};

__device__ __forceinline__ void wait_stage(unsigned addr, int parity) {
    asm volatile("{.reg .pred ready; wait_%=: mbarrier.try_wait.parity.shared::cta.b64 ready, "
                 "[%0], %1, 1000000; @!ready bra wait_%=;}" ::"r"(addr),
                 "r"(parity)
                 : "memory");
}

__device__ __forceinline__ void transfer_tile(void *dest, const CUtensorMap *map, int col, int row,
                                              unsigned barrier) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3}], [%4];" ::"r"((unsigned)__cvta_generic_to_shared(dest)),
                 "l"(map), "r"(col), "r"(row), "r"(barrier)
                 : "memory");
}

template <int M, int N, int WM, int WN, int Stages, int Products = 3>
__global__ __launch_bounds__(32 + 32 * (M / WM) * (N / WN)) void triple_tma(
    const __grid_constant__ TensorMaps maps, const __grid_constant__ TripleOperands op,
    float *out) {
    constexpr int warps = (M / WM) * (N / WN), bytes = (M + N) * 64;
    extern __shared__ __align__(1024) uint4 tiles[];
    __shared__ unsigned long long full[Stages], empty[Stages];
    const int lane = threadIdx.x % 32;
    int linear = blockIdx.y * gridDim.x + blockIdx.x;
    const int row0 = (linear % gridDim.y) * M, col0 = (linear / gridDim.y) * N;
    if (!threadIdx.x) {
#pragma unroll
        for (int i = 0; i < Stages; ++i) {
            unsigned f = __cvta_generic_to_shared(full + i),
                     e = __cvta_generic_to_shared(empty + i);
            asm volatile(
                "mbarrier.init.shared::cta.b64 [%0], 1; mbarrier.init.shared::cta.b64 [%1], %2;" ::
                    "r"(f),
                "r"(e), "r"(warps)
                : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        if (!lane) {
            int seq = 0;
            for (int phase = 0; phase < Products; ++phase) {
                int k = phase ? op.group_k : op.full_k;
                for (int col = 0; col < k / 2; col += 64, ++seq) {
                    int stage = seq % Stages;
                    unsigned e = __cvta_generic_to_shared(empty + stage),
                             f = __cvta_generic_to_shared(full + stage);
                    wait_stage(e, 1 ^ ((seq / Stages) & 1));
                    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(f),
                                 "r"(bytes)
                                 : "memory");
                    uint4 *tile = tiles + stage * (M + N) * 4;
                    transfer_tile(tile, &maps.a[phase], col, row0, f);
                    transfer_tile(tile + M * 4, &maps.b[phase], col, col0, f);
                }
            }
        }
        return;
    }
    const int warp = threadIdx.x / 32 - 1, wm = (warp / (N / WN)) * WM, wn = (warp % (N / WN)) * WN;
    float result[WM / 16][WN / 8][4];
    int seq = 0;
    auto phase_body = [&](auto tag) {
        constexpr int phase = decltype(tag)::value;
        float acc[WM / 16][WN / 8][4] = {};
        const int k = phase ? op.group_k : op.full_k;
        for (int begin = 0; begin < k; begin += 128, ++seq) {
            const int stage = seq % Stages;
            wait_stage(__cvta_generic_to_shared(full + stage), (seq / Stages) & 1);
            consume_tile<M, WM, WN>(tiles + stage * (M + N) * 4, wm, wn, acc);
            asm volatile("bar.sync 2, %0;" ::"r"(32 * warps) : "memory");
            if (!lane)
                asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(
                                 (unsigned)__cvta_generic_to_shared(empty + stage))
                             : "memory");
        }
#pragma unroll
        for (int i = 0; i < WM / 16; ++i)
#pragma unroll
            for (int j = 0; j < WN / 8; ++j)
#pragma unroll
                for (int v = 0; v < 4; ++v) {
                    int t = row0 + wm + 16 * i + lane / 4 + (v / 2) * 8,
                        c = col0 + wn + 8 * j + 2 * (lane % 4) + v % 2;
                    float &y = result[i][j][v], dot = acc[i][j][v];
                    if (!phase)
                        y = __fmul_rn(op.weight_radix * op.activation_radix * dot,
                                      op.base_scale[t]);
                    else if (phase == 1) {
                        y = __fmaf_rn(op.correction_radix * dot, op.correction_scale[t], y);
                        if constexpr (Products == 2)
                            out[size_t(t) * op.output_stride + c] = y * op.output_scale[c];
                    }
                    else {
                        y = __fmaf_rn(__fmul_rn(op.weight_radix * dot, op.base_scale[t]),
                                      op.weight_sum_scale[c], y);
                        out[size_t(t) * op.output_stride + c] = y * op.output_scale[c];
                    }
                }
    };
    phase_body(std::integral_constant<int, 0>{});
    phase_body(std::integral_constant<int, 1>{});
    if constexpr (Products == 3) phase_body(std::integral_constant<int, 2>{});
}

template <int M, int N, int WM, int WN, int Stages, int Products = 3>
static bool launch_tma(TripleOperands op, float *out, int m, int n, cudaStream_t stream) {
    static const auto encode = [] {
        void *fn = nullptr;
        cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault);
        return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(fn);
    }();
    if (!encode)
        return false;
    TensorMaps maps{};
    for (int phase = 0; phase < Products; ++phase) {
        cuuint64_t pitch = (phase ? op.group_k : op.full_k) / 2;
        for (int w = 0; w < 2; ++w) {
            cuuint64_t dims[2] = {pitch, static_cast<unsigned>(w ? n : m)};
            cuuint32_t box[2] = {64, unsigned(w ? N : M)}, steps[2] = {1, 1};
            auto data = w ? op.weight[phase] : op.activation[phase];
            if (encode(w ? &maps.b[phase] : &maps.a[phase], CU_TENSOR_MAP_DATA_TYPE_UINT8, 2,
                       const_cast<unsigned char *>(data), dims, &pitch, box, steps,
                       CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
                       CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                       CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
                return false;
        }
    }
    constexpr int bytes = (M + N) * 64 * Stages;
    auto kernel = triple_tma<M, N, WM, WN, Stages, Products>;
    if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
        cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    kernel<<<dim3(n / N, m / M), 32 + 32 * (M / WM) * (N / WN), bytes, stream>>>(maps, op, out);
    return true;
}
extern "C" int shq_e0m3_double(TripleOperands op, float *out, int m, int n, void *stream) {
    return !launch_tma<128, 128, 64, 32, 3, 2>(op, out, m, n, (cudaStream_t)stream);
}
extern "C" int shq_e0m3_triple(TripleOperands operands, float *out, int m, int n, void *stream) {
    // Short token tiles expose more CTAs when there are few rows of activations.
    if (m == 64 && launch_tma<32, 64, 16, 16, 4>(operands, out, m, n, (cudaStream_t)stream))
        return cudaGetLastError() != cudaSuccess;
    if (m >= 128 && m <= 256 && m % 64 == 0 &&
        launch_tma<64, 64, 32, 32, 3>(operands, out, m, n, (cudaStream_t)stream))
        return cudaGetLastError() != cudaSuccess;
    if (m >= 512 && m % 128 == 0 &&
        launch_tma<128, 128, 64, 32, 3>(operands, out, m, n, (cudaStream_t)stream))
        return cudaGetLastError() != cudaSuccess;
    // The caller uses the general kernels for partial tiles and unaligned K.
    if (m >= 1024 && m % 128 == 0)
        gemm_pipeline<128, 128, 64, 64, true>
            <<<dim3(n / 128, m / 128), 128, 0, (cudaStream_t)stream>>>(nullptr, nullptr, out, n, 0,
                                                                       operands);
    else
        gemm_pipeline<64, 128, 32, 64, true>
            <<<dim3(n / 128, m / 64), 128, 0, (cudaStream_t)stream>>>(nullptr, nullptr, out, n, 0,
                                                                      operands);
    return cudaGetLastError() != cudaSuccess;
}

__device__ __forceinline__ unsigned q2_e0m3(unsigned x) {
    x=(x|(x<<8))&0x00ff00ffu;
    x=(x|(x<<4))&0x0f0f0f0fu;
    x=(x|(x<<2))&0x33333333u;
    unsigned low=x&0x11111111u, sign=(x>>1)&0x11111111u;
    return (sign<<3)|low|((sign&~low)<<1);
}
// GEMV transposes the MMA tile: sixteen output channels are the A operand
// and the single token is column zero of B. Only its four fragment lanes
// are live per group of sixteen channels.
__global__ void triple_token(TripleOperands op, float *out) {
    constexpr int warps = 16;
    int lane=threadIdx.x%32, warp=threadIdx.x/32, row=blockIdx.x*16+lane/4;
    __shared__ float partial[3][16][warps + 1];
#pragma unroll
    for (int phase=0; phase<3; ++phase) {
        int k=phase ? op.group_k : op.full_k;
        const unsigned *w=phase ? reinterpret_cast<const unsigned *>(op.weight[phase])+size_t(row)*k/8 : nullptr;
        const unsigned *x=reinterpret_cast<const unsigned *>(op.activation[phase]);
        float4 c={};
        for (int b=warp*8+lane%4; b<k/8; b+=warps*8) {
            unsigned a0,a1,a2,a3;
            if (!phase) {
                auto pair=reinterpret_cast<const uint2 *>(op.weight[0])[
                    (size_t(blockIdx.x)*(k/64)+b/8)*32+lane];
                a0=q2_e0m3(pair.x&65535); a2=q2_e0m3(pair.x>>16);
                a1=q2_e0m3(pair.y&65535); a3=q2_e0m3(pair.y>>16);
            } else {
                a0=w[b]; a1=w[k+b]; a2=w[b+4]; a3=w[k+b+4];
            }
            unsigned b0=lane<4 ? x[b] : 0, b1=lane<4 ? x[b+4] : 0;
            unsigned unit=0x38383838u;
            unsigned short zero=0;
            asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col."
                         "f32.e2m1.e2m1.f32.ue4m3 "
                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, "
                         "{%10}, {%11,%12};"
                         : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w)
                         : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(unit),"h"(zero),"h"(zero));
        }
        if (lane % 4 == 0) {
            partial[phase][lane / 4][warp] = c.x;
            partial[phase][8 + lane / 4][warp] = c.z;
        }
    }
    __syncthreads();
    int col = blockIdx.x * 16 + warp;
    float dots[3];
#pragma unroll
    for (int phase = 0; phase < 3; ++phase) {
        float d = lane < warps ? partial[phase][warp][lane] : 0;
        for (int step = warps / 2; step; step /= 2)
            d += __shfl_down_sync(0xffffffff, d, step);
        dots[phase] = d;
    }
    if (lane) return;
    float v=__fmul_rn(op.weight_radix*op.activation_radix*dots[0],op.base_scale[0]);
    v=__fmaf_rn(op.correction_radix*dots[1],op.correction_scale[0],v);
    v=__fmaf_rn(__fmul_rn(op.weight_radix*dots[2],op.base_scale[0]),op.weight_sum_scale[col],v);
    out[col]=v*op.output_scale[col];
}

extern "C" int shq_e0m3_q2_token(TripleOperands operands,float *out,int m,int n,void *stream) {
    if(m!=1 || n%16) return 1;
    triple_token<<<n / 16, 512, 0, (cudaStream_t)stream>>>(operands, out);
    return cudaGetLastError()!=cudaSuccess;
}

__global__ void triple_small(TripleOperands op, float *out, int m, int n) {
    constexpr int warps = 8;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int mr = blockIdx.y * 16, nr = blockIdx.x * 8;
    __shared__ float4 partial[3][warps][32];
#pragma unroll
    for (int phase = 0; phase < 3; ++phase) {
        float4 dot = {};
        warp_product<true>(op.activation[phase], op.weight[phase], m, n,
                           phase ? op.group_k : op.full_k, mr, nr, dot);
        partial[phase][warp][lane] = dot;
    }
    __syncthreads();
    // A warp writes one component of the 16x8 output fragment.
    if (warp >= 4)
        return;
    int row = mr + lane / 4 + 8 * (warp / 2), col = nr + 2 * (lane % 4) + warp % 2;
    if (row >= m || col >= n)
        return;
    float dots[3] = {};
#pragma unroll
    for (int phase = 0; phase < 3; ++phase)
#pragma unroll
        for (int w = 0; w < warps; ++w)
            dots[phase] += reinterpret_cast<float *>(&partial[phase][w][lane])[warp];
    float y = __fmul_rn(op.weight_radix * op.activation_radix * dots[0], op.base_scale[row]);
    y = __fmaf_rn(op.correction_radix * dots[1], op.correction_scale[row], y);
    y = __fmaf_rn(__fmul_rn(op.weight_radix * dots[2], op.base_scale[row]),
                  op.weight_sum_scale[col], y);
    out[size_t(row) * op.output_stride + col] = y * op.output_scale[col];
}

extern "C" int shq_e0m3_triple_small(TripleOperands operands, float *out, int m, int n,
                                     void *stream) {
    if (m >= 16 && m % 16 == 0 && n % 64 == 0 &&
        launch_tma<16, 64, 16, 32, 3>(operands, out, m, n, (cudaStream_t)stream))
        return cudaGetLastError() != cudaSuccess;
    triple_small<<<dim3((n + 7) / 8, (m + 15) / 16), 256, 0, (cudaStream_t)stream>>>(operands, out,
                                                                                     m, n);
    return cudaGetLastError() != cudaSuccess;
}
