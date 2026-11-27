#pragma once

#include "shifter/recipes/types/cuda/native/core/weight.h"
#include "shifter/recipes/types/cuda/native/core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace shifter_native::ops::detail {

using Bf16Launch = void (*)(const Tensor&, const Weight&, Tensor&, cudaStream_t);

} // namespace shifter_native::ops::detail
