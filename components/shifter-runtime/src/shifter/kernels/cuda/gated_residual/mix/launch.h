#pragma once

#include "shifter/kernels/cuda/gated_residual/mix/workspace.h"
#include "shifter/kernels/cuda/gated_residual/mix/select.h"

namespace shifter_native::ops::detail::hc::mix {
void launch(Kind kind, Operands operands, Plan plan, Scratch scratch, CudaExecutionView execution);
} // namespace shifter_native::ops::detail::hc::mix
