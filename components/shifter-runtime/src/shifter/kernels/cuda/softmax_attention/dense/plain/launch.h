#pragma once
#include "shifter/recipes/types/cuda/native/core/tensor.h"
#include <cuda_runtime.h>

namespace shifter_native::ops::detail {
void launch_plain_attention(const Tensor& q, const Tensor& k, const Tensor& v, Tensor& out,
                            cudaStream_t stream);
} // namespace shifter_native::ops::detail
