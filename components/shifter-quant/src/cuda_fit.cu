// SPDX-License-Identifier: Apache-2.0
#include "cuda_internal.cuh"
#include "shifter_quant/cuda.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <limits>
#include <vector>
namespace {
struct Buffer {
    void *pointer = nullptr;
    ~Buffer() { cudaFree(pointer); }
    bool allocate(size_t n) { return cudaMalloc(&pointer, n) == cudaSuccess; }
};
uint16_t bfword(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1)) >> 16);
}
float bffloat(uint16_t w) {
    uint32_t u = uint32_t(w) << 16;
    float x;
    std::memcpy(&x, &u, 4);
    return x;
}
__device__ int reconstruct(int q, int state, shq_codec_info c) {
    int p;
    if (c.shift_bits) {
        p = (q * (1 << c.append_bits) + (state & ((1 << c.append_bits) - 1))) *
            (1 << (state >> c.append_bits));
    } else
        p = q * (1 << c.append_bits) + state;
    int d = 1 << c.drop_lsb_bits;
    p = p >= 0 ? p / d : -((-p + d - 1) / d);
    return c.saturate ? max(c.clamp_min, min(c.clamp_max, p)) : p;
}
__global__ void rotate_weights(const float *w, float *out, const uint16_t *signs, int k) {
    __shared__ float v[512];
    int group = blockIdx.x, row = group / (k / 512), base = (group % (k / 512)) * 512;
    int j = threadIdx.x;
    v[j] = w[size_t(row) * k + base + j] * (signs[base + j] == 0xbf80 ? -1.f : 1.f);
    __syncthreads();
    for (int s = 1; s < 512; s *= 2) {
        float a = v[j], b = v[j ^ s];
        __syncthreads();
        v[j] = (j & s) ? b - a : a + b;
        __syncthreads();
    }
    out[size_t(row) * k + base + j] = v[j] * 0.04419417382415922f;
}
struct Result {
    double error;
    int state;
};
__device__ int nearest(float z, int state, shq_codec_info c) {
    int qmin = -(1 << (c.base_bits - 1)), qmax = -qmin - 1;
    int shift = c.shift_bits ? (state >> c.append_bits) : 0;
    int gain = 1 << (c.append_bits + shift), divisor = 1 << c.drop_lsb_bits;
    int offset = c.shift_bits ? (state & ((1 << c.append_bits) - 1)) * (1 << shift) : state;
    float code;
    if (gain >= divisor) {
        int off = offset >= 0 ? offset / divisor : -((-offset + divisor - 1) / divisor);
        code = rintf((z - off) / float(gain / divisor));
    } else
        code = ceilf((rintf(z) * divisor - offset) / float(gain));
    int q = int(fmaxf(float(qmin), fminf(float(qmax), code)));
    int p = reconstruct(q, state, c);
    // Check adjacent codes and saturation endpoints, keeping the lowest-error code.
    for (int candidate : {q - 1, q + 1, qmin, qmax})
        if (candidate >= qmin && candidate <= qmax) {
            int value = reconstruct(candidate, state, c);
            if (fabsf(z - value) < fabsf(z - p)) {
                q = candidate;
                p = value;
            }
        }
    return q;
}
__device__ Result fit_group(const float *w, const float *ci, float co, int start,
                            shq_codec_info c) {
    Result best{1e300, 0};
    int rmin = c.group_signed ? -(1 << (c.group_bits - 1)) : 0;
    int rmax = c.group_signed ? -rmin - 1 : (1 << c.group_bits) - 1;
    for (int state = rmin; state <= rmax; ++state) {
        double error = 0;
        for (unsigned j = 0; j < c.group_size; ++j) {
            float target = w[start + j], z = target / (ci[start + j] * co);
            int q = nearest(z, state, c), p = reconstruct(q, state, c);
            double d = double(target) - double(p * co * ci[start + j]);
            error += d * d;
        }
        if (error < best.error)
            best = {error, state};
    }
    return best;
}
__global__ void fit_rows(const float *w, const float *ci, int8_t *q, int8_t *r, uint16_t *co,
                         double *losses, int n, int k, shq_codec_info c, float extent) {
    __shared__ float maxima[256], peak, scale, best_scale;
    __shared__ double errors[256], best_loss;
    int row = blockIdx.x, tid = threadIdx.x;
    const float *target = w + size_t(row) * k;
    float maximum = 0;
    for (int j = tid; j < k; j += 256)
        maximum = fmaxf(maximum, fabsf(target[j] / ci[j]));
    maxima[tid] = maximum;
    __syncthreads();
    for (int step = 128; step; step /= 2) {
        if (tid < step)
            maxima[tid] = fmaxf(maxima[tid], maxima[tid + step]);
        __syncthreads();
    }
    if (!tid) {
        peak = maxima[0];
        best_loss = 1e300;
        best_scale = 1;
    }
    __syncthreads();
    for (int candidate = 0; candidate < 13; ++candidate) {
        if (!tid)
            scale = __bfloat162float(
                __float2bfloat16_rn(fmaxf(peak * ((1.f - .04f * candidate) / extent), 1e-30f)));
        __syncthreads();
        double error = 0;
        for (int g = tid; g < k / int(c.group_size); g += 256)
            error += fit_group(target, ci, scale, g * c.group_size, c).error;
        errors[tid] = error;
        __syncthreads();
        for (int step = 128; step; step /= 2) {
            if (tid < step)
                errors[tid] += errors[tid + step];
            __syncthreads();
        }
        if (!tid && errors[0] < best_loss) {
            best_loss = errors[0];
            best_scale = scale;
        }
        __syncthreads();
    }
    if (!tid) {
        co[row] = __bfloat16_as_ushort(__float2bfloat16_rn(peak == 0 ? 1 : best_scale));
        losses[row] = best_loss;
    }
    for (int g = tid; g < k / int(c.group_size); g += 256) {
        auto result = fit_group(target, ci, best_scale, g * c.group_size, c);
        r[size_t(row) * (k / c.group_size) + g] = peak == 0 ? 0 : result.state;
        for (unsigned j = 0; j < c.group_size; ++j)
            q[size_t(row) * k + g * c.group_size + j] =
                peak == 0 ? 0
                          : nearest(target[g * c.group_size + j] /
                                        (ci[g * c.group_size + j] * best_scale),
                                    result.state, c);
    }
}
__global__ void update_channels(const float *w, const int8_t *q, const int8_t *r,
                                const uint16_t *co, float *update, int n, int k, shq_codec_info c) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= k)
        return;
    double xy = 0, xx = 0;
    for (int row = 0; row < n; ++row) {
        int p = reconstruct(q[size_t(row) * k + col],
                            r[size_t(row) * (k / c.group_size) + col / c.group_size], c);
        float value = p * __bfloat162float(__ushort_as_bfloat16(co[row]));
        xy += double(w[size_t(row) * k + col]) * value;
        xx += double(value) * value;
    }
    update[col] = float(fmax(xy / fmax(xx, 1e-30), 1e-30));
}
} // namespace
extern "C" shq_status shq_cuda_fit(shq_codec codec, size_t rows, size_t columns,
                                   const float *values, size_t value_count, const uint16_t *signs,
                                   size_t sign_count, unsigned iterations, int device, int8_t *base,
                                   size_t base_count, int8_t *groups, size_t group_count,
                                   uint16_t *scale_out, size_t out_count, uint16_t *scale_in,
                                   size_t in_count) {
    if (!rows || !columns || columns > 65536 || rows > size_t(INT32_MAX) / columns ||
        iterations > 64 || !values || !base || !scale_out || !scale_in)
        return SHQ_INVALID_ARGUMENT;
    size_t count = rows * columns;
    shq_codec_info c{};
    c.struct_size = sizeof(c);
    auto s = shq_get_codec_info(codec, &c);
    if (s != SHQ_OK)
        return s;
    if (columns % c.block_elements || value_count != count || base_count < count ||
        (c.group_bits && (!groups || group_count < count / c.group_size)) || out_count < rows ||
        in_count < columns || (signs ? (sign_count != columns || columns % 512) : sign_count != 0))
        return SHQ_INVALID_ARGUMENT;
    for (size_t i = 0; i < count; ++i)
        if (!std::isfinite(values[i]))
            return SHQ_NONFINITE;
    if (signs)
        for (size_t i = 0; i < columns; ++i)
            if (signs[i] != 0x3f80 && signs[i] != 0xbf80)
                return SHQ_INVALID_ARGUMENT;
    shq_detail::DeviceScope scope(device);
    if (scope.status != cudaSuccess)
        return SHQ_UNSUPPORTED;
    try {
        Buffer input, rotated, q, r, co, ci, loss, update, signbuf, bq, br, bco;
        if (!input.allocate(count * 4) || !rotated.allocate(count * 4) || !q.allocate(count) ||
            !r.allocate(count / c.group_size) || !co.allocate(rows * 2) ||
            !ci.allocate(columns * 4) || !loss.allocate(rows * 8) ||
            !update.allocate(columns * 4) || !bq.allocate(count) ||
            !br.allocate(count / c.group_size) || !bco.allocate(rows * 2))
            return SHQ_OUT_OF_MEMORY;
        if (cudaMemcpy(input.pointer, values, count * 4, cudaMemcpyHostToDevice) != cudaSuccess)
            return SHQ_UNSUPPORTED;
        const float *target = (float *)input.pointer;
        if (signs) {
            if (!signbuf.allocate(columns * 2))
                return SHQ_OUT_OF_MEMORY;
            cudaMemcpy(signbuf.pointer, signs, columns * 2, cudaMemcpyHostToDevice);
            rotate_weights<<<count / 512, 512>>>((float *)input.pointer, (float *)rotated.pointer,
                                                 (uint16_t *)signbuf.pointer, int(columns));
            target = (float *)rotated.pointer;
        }
        std::vector<float> channel(columns, 1), next(columns), logs(columns);
        std::vector<uint16_t> best_ci(columns, 0x3f80);
        std::vector<double> errors(rows);
        double best = std::numeric_limits<double>::infinity();
        float extent = 0;
        int rmin = c.group_signed ? -(1 << (c.group_bits - 1)) : 0,
            rmax = c.group_signed ? -rmin - 1 : (1 << c.group_bits) - 1;
        for (int state = rmin; state <= rmax; ++state)
            for (int code = -(1 << (c.base_bits - 1)); code < (1 << (c.base_bits - 1)); ++code) {
                int p;
                if (c.shift_bits) {
                    p = (code * (1 << c.append_bits) + (state & ((1 << c.append_bits) - 1))) *
                        (1 << (state >> c.append_bits));
                } else
                    p = code * (1 << c.append_bits) + state;
                int d = 1 << c.drop_lsb_bits;
                p = p >= 0 ? p / d : -((-p + d - 1) / d);
                if (c.saturate)
                    p = std::max(c.clamp_min, std::min(c.clamp_max, p));
                extent = std::max(extent, float(std::abs(p)));
            }
        for (unsigned iteration = 0; iteration <= iterations; ++iteration) {
            cudaMemcpy(ci.pointer, channel.data(), columns * 4, cudaMemcpyHostToDevice);
            fit_rows<<<rows, 256>>>(target, (float *)ci.pointer, (int8_t *)q.pointer,
                                    (int8_t *)r.pointer, (uint16_t *)co.pointer,
                                    (double *)loss.pointer, int(rows), int(columns), c,
                                    std::max(extent, 1.f));
            if (cudaMemcpy(errors.data(), loss.pointer, rows * 8, cudaMemcpyDeviceToHost) !=
                cudaSuccess)
                return SHQ_UNSUPPORTED;
            double total = 0;
            for (auto error : errors)
                total += error;
            if (total < best) {
                best = total;
                cudaMemcpy(bq.pointer, q.pointer, count, cudaMemcpyDeviceToDevice);
                cudaMemcpy(br.pointer, r.pointer, count / c.group_size, cudaMemcpyDeviceToDevice);
                cudaMemcpy(bco.pointer, co.pointer, rows * 2, cudaMemcpyDeviceToDevice);
                for (size_t j = 0; j < columns; ++j)
                    best_ci[j] = bfword(channel[j]);
            }
            if (iteration < iterations) {
                update_channels<<<(columns + 255) / 256, 256>>>(
                    target, (int8_t *)q.pointer, (int8_t *)r.pointer, (uint16_t *)co.pointer,
                    (float *)update.pointer, int(rows), int(columns), c);
                if (cudaMemcpy(next.data(), update.pointer, columns * 4, cudaMemcpyDeviceToHost) !=
                    cudaSuccess)
                    return SHQ_UNSUPPORTED;
                for (size_t j = 0; j < columns; ++j)
                    logs[j] = std::log2(std::max(next[j], 1e-30f));
                auto sorted = logs;
                std::sort(sorted.begin(), sorted.end());
                float median = (sorted[(columns - 1) / 2] + sorted[columns / 2]) * .5f;
                for (size_t j = 0; j < columns; ++j)
                    channel[j] =
                        bffloat(bfword(std::clamp(std::exp2(logs[j] - median), .25f, 4.f)));
            }
        }
        if (!std::isfinite(best))
            return SHQ_NONFINITE;
        if (cudaMemcpy(base, bq.pointer, count, cudaMemcpyDeviceToHost) != cudaSuccess ||
            (c.group_bits && cudaMemcpy(groups, br.pointer, count / c.group_size,
                                        cudaMemcpyDeviceToHost) != cudaSuccess) ||
            cudaMemcpy(scale_out, bco.pointer, rows * 2, cudaMemcpyDeviceToHost) != cudaSuccess)
            return SHQ_UNSUPPORTED;
        std::copy(best_ci.begin(), best_ci.end(), scale_in);
        return SHQ_OK;
    } catch (const std::bad_alloc &) {
        return SHQ_OUT_OF_MEMORY;
    } catch (...) {
        return SHQ_INVALID_ARGUMENT;
    }
}
