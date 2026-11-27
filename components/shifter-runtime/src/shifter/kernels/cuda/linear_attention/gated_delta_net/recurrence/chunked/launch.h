#pragma once

#include "shifter/recipes/types/cuda/native/core/device.h"
#include "shifter/kernels/cuda/linear_attention/gated_delta_net/recurrence/chunked/workspace.h"

namespace shifter_native::ops::detail::gated_delta_net::chunked {
void launch_prepare(const RecurrenceOperands& args, QkChunk* qk, ControlChunk* control,
                    bool normalize_qk, cudaStream_t stream);
void launch_recurrence(const RecurrenceOperands& args, const QkChunk* qk,
                       const ControlChunk* control, int value_tile, cudaStream_t stream);
} // namespace shifter_native::ops::detail::gated_delta_net::chunked
