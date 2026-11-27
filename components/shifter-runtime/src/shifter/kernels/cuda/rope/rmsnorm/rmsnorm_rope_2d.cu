#include "shifter/kernels/cuda/rope/kernels/axial64.cuh"
#include "shifter/recipes/types/cuda/native/core/device.h"

namespace shifter_native::ops::detail {
void launch_normalized_axial64(AxialRope64Arguments a, cudaStream_t stream) {
    launch_axial_rope64<true, 8>(a, stream);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace shifter_native::ops::detail
