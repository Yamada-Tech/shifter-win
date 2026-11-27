#include "shifter/kernels/cuda/sampling/full_vocabulary/launch.h"

#include "shifter/kernels/cuda/sampling/kernels/distribution.cuh"
#include "shifter/kernels/cuda/sampling/kernels/random.cuh"

#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace shifter_native::ops::full_vocabulary {
namespace {

using sampling_detail::TokenRow;
using sampling_detail::sampling_adjusted_logit;
using sampling_detail::sampling_uniform;

constexpr int kThreads = 256;
constexpr int kItems = 4;
constexpr int kTile = kThreads * kItems;
using ReduceFloat = cub::BlockReduce<float, kThreads>;
using ReduceInt = cub::BlockReduce<int, kThreads>;
using Scan = cub::BlockScan<float, kThreads>;

struct Maximum {
    template<class T>
    __device__ T operator()(T left, T right) const { return left < right ? right : left; }
};

struct TileMass {
    float maximum;
    float mass;
};

struct Draw {
    int column;
    int tile;
    float target;
};

using Rank = unsigned long long;
struct Filter {
    Rank cutoff;
    float maximum;
};

int tile_count(int domain) { return 1 + (domain - 1) / kTile; }

__device__ Rank rank(float value, int token) {
    if (!isfinite(value)) return 0;
    const unsigned bits = value == 0 ? 0 : __float_as_uint(value);
    const unsigned ordered = bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
    return (Rank(ordered) << 32) | ~static_cast<unsigned>(token);
}

__device__ float score(Rank key) {
    const auto ordered = static_cast<unsigned>(key >> 32);
    return __uint_as_float(ordered & 0x80000000u ? ordered ^ 0x80000000u : ~ordered);
}

__device__ float temperature(const SamplingConfig& policy) {
    return policy.temperature > 0 ? policy.temperature : 1.0f;
}

__device__ float logit(const __nv_bfloat16* values, int token, const SamplingConfig& policy,
                       TokenRow drafts, int column, const Filter* filter) {
    const float value = sampling_adjusted_logit(__bfloat162float(values[token]), token, policy, drafts, column);
    if (filter && (rank(value, token) < filter->cutoff ||
        (policy.temperature > 0 && policy.min_p > 0 &&
         expf((value - filter->maximum) / policy.temperature) < policy.min_p)))
        return -CUDART_INF_F;
    return value;
}

__global__ void prepare_ranks(const __nv_bfloat16* values, int domain, int column,
                              const SamplingConfig* config, const int* drafts,
                              const int* extent, Rank* keys) {
    const int token = blockIdx.x * blockDim.x + threadIdx.x;
    if (token < domain) {
        keys[token] = !extent || column <= *extent
            ? rank(sampling_adjusted_logit(__bfloat162float(values[token]), token, *config, TokenRow{drafts}, column), token)
            : 0;
    }
}

__device__ Rank top_k_cutoff(const Rank* ranks, int domain, int k) {
    // Keep ties at the top-k score threshold.
    return k > 0 && k < domain ? ranks[k - 1] & 0xffffffff00000000ull : 0;
}

__global__ void prepare_weights(const Rank* ranks, int domain,
                                const SamplingConfig* config, float* weights) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < domain) {
        float weight = 0;
        if (config->temperature > 0 && config->top_p < 1 && ranks[i] &&
            ranks[i] >= top_k_cutoff(ranks, domain, config->top_k)) {
            const float mass = expf((score(ranks[i]) - score(ranks[0])) / config->temperature);
            if (mass >= config->min_p) weight = mass;
        }
        weights[i] = weight;
    }
}

__global__ void set_filter(const Rank* ranks, const float* cumulative, int domain,
                           const SamplingConfig* config, Filter* out) {
    const float maximum = score(ranks[0]);
    Rank cutoff = top_k_cutoff(ranks, domain, config->top_k);
    if (config->temperature <= 0) {
        cutoff = ranks[0];
    } else if (config->top_p < 1 && cumulative[domain - 1] > 0) {
        const float target = config->top_p * cumulative[domain - 1];
        int left = 0, right = domain - 1;
        while (left < right) {
            const int index = left + (right - left) / 2;
            if (cumulative[index] < target) left = index + 1;
            else right = index;
        }
        cutoff = ranks[left];
    }
    *out = {cutoff, maximum};
}

// Use a local maximum for the sum. For a draft column the sum omits that draft,
// so it can also be used directly as the correction distribution after rejection.
__global__ void reduce_tiles(const __nv_bfloat16* logits, int domain, int physical,
                             int columns, const SamplingConfig* configs,
                             const int* drafts, const int* extents,
                             const Filter* filters, TileMass* tiles) {
    const int row = blockIdx.y / columns;
    const int column = blockIdx.y % columns;
    const int extent = extents ? extents[row] : 0;
    if (column > extent) return;
    const auto cfg = configs[row];
    const auto* filter = filters ? filters + blockIdx.y : nullptr;
    const TokenRow prefix{drafts ? drafts + row * (columns - 1) : nullptr, 1};
    const int excluded = column < extent ? prefix[column] : -1;
    const auto* values = logits + static_cast<std::size_t>(blockIdx.y) * physical;
    const int begin = blockIdx.x * kTile;
    float logits_local[kItems];
    float best = -CUDART_INF_F;
    #pragma unroll
    for (int i = 0; i < kItems; ++i) {
        const int token = begin + i * kThreads + threadIdx.x;
        const float value = token < domain && token != excluded
            ? logit(values, token, cfg, prefix, column, filter) : -CUDART_INF_F;
        logits_local[i] = isfinite(value) ? value : -CUDART_INF_F;
        best = fmaxf(best, logits_local[i]);
    }
    __shared__ ReduceFloat::TempStorage scratch;
    __shared__ float maximum;
    const float block_best = ReduceFloat(scratch).Reduce(best, Maximum{});
    if (threadIdx.x == 0) maximum = block_best;
    __syncthreads();
    float mass = 0.0f;
    if (isfinite(maximum)) {
        #pragma unroll
        for (int i = 0; i < kItems; ++i)
            mass += expf((logits_local[i] - maximum) / temperature(cfg));
    }
    const float block_mass = ReduceFloat(scratch).Sum(mass);
    if (threadIdx.x == 0) tiles[blockIdx.y * gridDim.x + blockIdx.x] = {maximum, block_mass};
}

__device__ float scale_mass(TileMass tile, float maximum, float temperature) {
    return tile.mass > 0 ? tile.mass * expf((tile.maximum - maximum) / temperature) : 0.0f;
}

__global__ void choose_draw(const __nv_bfloat16* logits, int physical, int columns,
                            int tile_count, const SamplingConfig* configs,
                            const int* positions, int purpose, const int* drafts,
                            const int* extents, const Filter* filters,
                            const TileMass* tiles, Draw* draws,
                            int* tokens, int* counts) {
    const int row = blockIdx.x;
    const int extent = extents ? extents[row] : 0;
    const TokenRow prefix{drafts ? drafts + row * (columns - 1) : nullptr, 1};
    const auto cfg = configs[row];
    const float temp = temperature(cfg);
    __shared__ ReduceFloat::TempStorage scratch;
    __shared__ float maximum;
    __shared__ bool draw_here;
    for (int col = 0; col <= extent; ++col) {
        const auto* column_tiles = tiles + (row * columns + col) * tile_count;
        float best = -CUDART_INF_F;
        for (int tile = threadIdx.x; tile < tile_count; tile += kThreads)
            best = fmaxf(best, column_tiles[tile].maximum);
        const float block_best = ReduceFloat(scratch).Reduce(best, Maximum{});
        if (threadIdx.x == 0) maximum = block_best;
        __syncthreads();
        float mass = 0.0f;
        for (int tile = threadIdx.x; tile < tile_count; tile += kThreads)
            mass += scale_mass(column_tiles[tile], maximum, temp);
        const float sum = ReduceFloat(scratch).Sum(mass);
        if (threadIdx.x == 0) {
            const int position = positions[row] + (drafts ? col + 1 : 0);
            draw_here = col == extent;
            if (!draw_here) {
                const auto* values = logits + static_cast<std::size_t>(row * columns + col) * physical;
                const auto* filter = filters ? filters + row * columns + col : nullptr;
                const float d = logit(values, prefix[col], cfg, prefix, col, filter);
                const float max_with_draft = fmaxf(d, maximum);
                const float draft_mass = isfinite(d) ? expf((d - max_with_draft) / temp) : 0.0f;
                const float other_mass = sum > 0
                    ? sum * expf((maximum - max_with_draft) / temp) : 0.0f;
                const float u = sampling_uniform(cfg.seed, position, kSamplePurposeSpeculativeAccept, 0);
                draw_here = u * (draft_mass + other_mass) >= draft_mass;
            }
            if (draw_here) {
                const int draw_purpose = !drafts ? purpose : col == extent
                    ? kSamplePurposeSpeculativeBonus : kSamplePurposeSpeculativeCorrection;
                float threshold = sampling_uniform(cfg.seed, position, draw_purpose, 0) * sum;
                Draw draw{col, -1, 0.0f};
                for (int tile = 0; tile < tile_count; ++tile) {
                    const float scaled = scale_mass(column_tiles[tile], maximum, temp);
                    if (scaled <= 0) continue;
                    const float local_mass = column_tiles[tile].mass;
                    draw.tile = tile;
                    // Handle the upper endpoint if sum and the ordered tile scan
                    // differ by rounding. The draw remains inside a live tile.
                    draw.target = nextafterf(local_mass, 0);
                    if (threshold < scaled) {
                        draw.target = fminf((threshold / scaled) * local_mass, draw.target);
                        break;
                    }
                    threshold -= scaled;
                }
                draws[row] = draw;
                for (int i = 0; i < col; ++i) tokens[row * columns + i] = prefix[i];
                for (int i = col + 1; i < columns; ++i) tokens[row * columns + i] = 0;
                if (counts) counts[row] = col + 1;
            }
        }
        __syncthreads();
        if (draw_here) return;
    }
}

__global__ void draw_token(const __nv_bfloat16* logits, int domain, int physical, int columns,
                           int tile_count, const SamplingConfig* configs, const int* drafts,
                           const int* extents, const TileMass* tiles,
                           const Filter* filters, const Draw* draws, int* tokens) {
    const int row = blockIdx.x;
    const auto draw = draws[row];
    if (draw.tile < 0) {
        if (threadIdx.x == 0) tokens[row * columns + draw.column] = -1;
        return;
    }
    const int column = row * columns + draw.column;
    const auto* values = logits + static_cast<std::size_t>(column) * physical;
    const float maximum = tiles[column * tile_count + draw.tile].maximum;
    const auto cfg = configs[row];
    const auto* filter = filters ? filters + column : nullptr;
    const TokenRow prefix{drafts ? drafts + row * (columns - 1) : nullptr, 1};
    const int excluded = extents && draw.column < extents[row] ? prefix[draw.column] : -1;
    const int begin = draw.tile * kTile + threadIdx.x * kItems;
    float masses[kItems];
    float local = 0.0f;
    int last = -1;
    #pragma unroll
    for (int i = 0; i < kItems; ++i) {
        const int id = begin + i;
        const float value = id < domain && id != excluded
            ? logit(values, id, cfg, prefix, draw.column, filter) : -CUDART_INF_F;
        masses[i] = isfinite(value) ? expf((value - maximum) / temperature(cfg)) : 0.0f;
        local += masses[i];
        if (masses[i] > 0) last = id;
    }
    __shared__ union {
        Scan::TempStorage scan;
        ReduceInt::TempStorage reduction;
    } scratch;
    __shared__ int selected;
    if (threadIdx.x == 0) selected = domain;
    float prefix_mass;
    Scan(scratch.scan).ExclusiveSum(local, prefix_mass);
    __syncthreads();
    if (prefix_mass <= draw.target && draw.target < prefix_mass + local) {
        #pragma unroll
        for (int i = 0; i < kItems; ++i) {
            prefix_mass += masses[i];
            if (masses[i] > 0 && draw.target < prefix_mass) {
                atomicMin(&selected, begin + i);
                break;
            }
        }
    }
    __syncthreads();
    if (selected == domain) {
        const int last_live = ReduceInt(scratch.reduction).Reduce(last, Maximum{});
        if (threadIdx.x == 0) selected = last_live;
    }
    if (threadIdx.x == 0) tokens[column] = selected;
}

} // namespace

FilterPlan plan_filters(int domain) {
    FilterPlan plan;
    CUDA_CHECK(cub::DeviceRadixSort::SortKeysDescending(
        nullptr, plan.sort_bytes, static_cast<const Rank*>(nullptr), static_cast<Rank*>(nullptr), domain));
    CUDA_CHECK(cub::DeviceScan::InclusiveSum(
        nullptr, plan.scan_bytes, static_cast<const float*>(nullptr), static_cast<float*>(nullptr), domain));
    return plan;
}

std::size_t workspace_bytes(int domain, int columns, int batch, const FilterPlan* filters) {
    if (domain <= 0 || columns < 1 || columns > 16 || batch < 1 || batch > 8)
        throw std::invalid_argument("invalid full-vocabulary sampling geometry");
    const auto draw_bytes = static_cast<std::size_t>(tile_count(domain)) * columns * batch * sizeof(TileMass)
        + batch * sizeof(Draw) + 255;
    if (!filters) return draw_bytes;
    return draw_bytes + std::size_t(domain) * (2 * sizeof(Rank) + 2 * sizeof(float)) +
           std::size_t(columns) * batch * sizeof(Filter) +
           std::max(filters->sort_bytes, filters->scan_bytes) + 6 * 255;
}

void launch(const Tensor& logits, int domain, const SamplingConfig* configs,
            const Tensor& positions, int purpose, const Tensor* drafts,
            const Tensor* extents, Tensor& tokens, Tensor* counts,
            MemoryArena& workspace, CudaExecutionView execution, const FilterPlan* filters) {
    const int columns = drafts ? logits.ne[1] : 1;
    const int batch = drafts ? logits.ne[2] : logits.ne[1];
    const int tiles = tile_count(domain);
    auto scope = workspace.scope();
    auto* masses = static_cast<TileMass*>(
        workspace.alloc_bytes(static_cast<std::size_t>(tiles) * columns * batch * sizeof(TileMass)).data);
    auto* draws = static_cast<Draw*>(workspace.alloc_bytes(batch * sizeof(Draw)).data);
    const auto stream = execution.stream();
    const auto* values = static_cast<const __nv_bfloat16*>(logits.data);
    const auto* ids = drafts ? static_cast<const int*>(drafts->data) : nullptr;
    const auto* lengths = extents ? static_cast<const int*>(extents->data) : nullptr;
    auto* result = static_cast<int*>(tokens.data);
    Filter* support = nullptr;
    if (filters) {
        support = static_cast<Filter*>(workspace.alloc_bytes(columns * batch * sizeof(Filter)).data);
        const auto n = std::size_t(domain);
        auto* keys = static_cast<Rank*>(workspace.alloc_bytes(n * sizeof(Rank)).data);
        auto* sorted = static_cast<Rank*>(workspace.alloc_bytes(n * sizeof(Rank)).data);
        auto* weights = static_cast<float*>(workspace.alloc_bytes(n * sizeof(float)).data);
        auto* cumulative = static_cast<float*>(workspace.alloc_bytes(n * sizeof(float)).data);
        auto* scratch = workspace.alloc_bytes(std::max(filters->sort_bytes, filters->scan_bytes)).data;
        const int blocks = 1 + (domain - 1) / kThreads;
        for (int row = 0; row < batch; ++row) {
            for (int col = 0; col < columns; ++col) {
                const int index = row * columns + col;
                prepare_ranks<<<blocks, kThreads, 0, stream>>>(
                    values + std::size_t(index) * logits.ne[0], domain, col, configs + row,
                    ids ? ids + row * (columns - 1) : nullptr, lengths ? lengths + row : nullptr, keys);
                CUDA_CHECK(cudaGetLastError());
                auto sort_bytes = filters->sort_bytes;
                CUDA_CHECK(cub::DeviceRadixSort::SortKeysDescending(
                    scratch, sort_bytes, keys, sorted, domain, 0, 64, stream));
                prepare_weights<<<blocks, kThreads, 0, stream>>>(sorted, domain, configs + row, weights);
                CUDA_CHECK(cudaGetLastError());
                auto scan_bytes = filters->scan_bytes;
                CUDA_CHECK(cub::DeviceScan::InclusiveSum(
                    scratch, scan_bytes, weights, cumulative, domain, stream));
                set_filter<<<1, 1, 0, stream>>>(sorted, cumulative, domain, configs + row, support + index);
                CUDA_CHECK(cudaGetLastError());
            }
        }
    }
    reduce_tiles<<<dim3(tiles, columns * batch), kThreads, 0, stream>>>(
        values, domain, logits.ne[0], columns, configs, ids, lengths, support, masses);
    CUDA_CHECK(cudaGetLastError());
    choose_draw<<<batch, kThreads, 0, stream>>>(
        values, logits.ne[0], columns, tiles, configs, static_cast<const int*>(positions.data),
        purpose, ids, lengths, support, masses, draws, result,
        counts ? static_cast<int*>(counts->data) : nullptr);
    CUDA_CHECK(cudaGetLastError());
    draw_token<<<batch, kThreads, 0, stream>>>(
        values, domain, logits.ne[0], columns, tiles, configs, ids, lengths, masses, support, draws, result);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace shifter_native::ops::full_vocabulary
