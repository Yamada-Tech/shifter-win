// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "shifter/recipes/types/cuda/native/core/device.h"
#include "shifter/recipes/types/cuda/native/core/platform.h"
#include <stdexcept>
#include <string>

namespace shifter_binding {
inline cudaDeviceProp device_properties(int ordinal) {
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (ordinal < 0 || ordinal >= count)
        throw std::invalid_argument("invalid CUDA device ordinal");
    cudaDeviceProp properties{};
    CUDA_CHECK(cudaGetDeviceProperties(&properties, ordinal));
    return properties;
}
inline bool compatible(const cudaDeviceProp &p) {
    return SHIFTER_NATIVE_COMPATIBLE_CAPABILITY(p.major * 10 + p.minor);
}
inline int checked_device(int ordinal) {
    auto p = device_properties(ordinal);
    if (!compatible(p))
        throw std::runtime_error(std::string("this native recipe build requires ") +
                                 SHIFTER_NATIVE_COMPILED_ARCHITECTURE + "; detected sm_" +
                                 std::to_string(p.major) + std::to_string(p.minor));
    return ordinal;
}
} // namespace shifter_binding
