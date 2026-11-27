// SPDX-License-Identifier: Apache-2.0
#ifndef SHIFTER_QUANT_CUDA_INTERNAL_CUH
#define SHIFTER_QUANT_CUDA_INTERNAL_CUH
#include <cuda_runtime.h>
namespace shq_detail {
class DeviceScope {
    int previous_ = -1;
    bool changed_ = false;

  public:
    cudaError_t status;
    explicit DeviceScope(int device) {
        status = cudaGetDevice(&previous_);
        if (status == cudaSuccess && previous_ != device) {
            status = cudaSetDevice(device);
            changed_ = status == cudaSuccess;
        }
    }
    ~DeviceScope() {
        if (changed_)
            cudaSetDevice(previous_);
    }
    DeviceScope(const DeviceScope &) = delete;
    DeviceScope &operator=(const DeviceScope &) = delete;
};
} // namespace shq_detail
#endif
