#pragma once

#include "shifter/regions/shared/cuda/moe/kernels/cuda/block_scaled/clamped/launch.h"

#include <span>

namespace shifter_native::ops::detail::moe_sigmoid {
struct ShapePolicy {
    moe_cuda::block_scaled::clamped::Plan (*select)(const SwiGLUProfile&, int tokens);
    std::span<const int> allocation_boundaries;
    int slice_tokens;
};

const ShapePolicy& nvfp4_h4096_i1024_e288_k8();
const ShapePolicy& fp8_h4096_i1024_e288_k8();
} // namespace shifter_native::ops::detail::moe_sigmoid
