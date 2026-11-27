#pragma once

#include "shifter/recipes/types/cuda/native/core/weight.h"
#include "shifter/native/include/shifter_native/ops/linear.h"
#include "shifter/kernels/cuda/linear/kernels/bf16/bf16_launch.h"

#include <cuda_runtime.h>

namespace shifter_native::ops::detail {

Bf16Launch select_bf16_a16_launch(std::int32_t n, std::int32_t k, std::int32_t t);
Bf16Launch select_bf16_launch(std::int32_t n, std::int32_t k, std::int32_t t, LinearPolicy policy);

void bf16_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                   cudaStream_t stream);

} // namespace shifter_native::ops::detail
