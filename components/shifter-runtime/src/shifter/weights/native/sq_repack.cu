// SPDX-License-Identifier: Apache-2.0
#include "shifter/weights/native/sq_repack.h"

namespace shifter_native::artifact {
namespace {

template<unsigned Width>
__global__ void split_blocks(const std::byte* packed, std::byte* codes,
                             std::byte* states, std::size_t blocks) {
    const auto index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= blocks) return;
    const auto* source = packed + index * (Width + 1);
    auto* destination = codes + index * Width;
    #pragma unroll
    for (unsigned i = 0; i < Width; ++i) destination[i] = source[i];
    states[index] = source[Width];
}

} // namespace

cudaError_t split_sq_blocks(const std::byte* packed, std::byte* codes, std::byte* states,
                           std::size_t blocks, unsigned width, cudaStream_t stream) {
    constexpr unsigned threads = 256;
    const auto grid = (blocks + threads - 1) / threads;
    switch (width) {
    case 16: split_blocks<16><<<grid, threads, 0, stream>>>(packed, codes, states, blocks); break;
    case 20: split_blocks<20><<<grid, threads, 0, stream>>>(packed, codes, states, blocks); break;
    case 24: split_blocks<24><<<grid, threads, 0, stream>>>(packed, codes, states, blocks); break;
    default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

} // namespace shifter_native::artifact
