#include "shifter/native/include/shifter_native/ops/dynamic_grouped_conv.h"

#include <stdexcept>

namespace shifter_native::ops {

std::size_t linear_dynamic_grouped_conv_add_workspace_capacity_bytes(int, int, int, int, int) {
    throw std::invalid_argument("the archived DFlash2 convolution projection requires offline conversion");
}

void linear_dynamic_grouped_conv_add(const Tensor&, const Weight&, const Tensor&, const Tensor&,
                                     Tensor&, MemoryArena&, CudaExecutionView) {
    throw std::invalid_argument("the archived DFlash2 convolution projection requires offline conversion");
}

} // namespace shifter_native::ops
