// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <map>
#include <string>
namespace shifter::recipes::qwen35 {
inline const std::map<std::string, std::string> &region_components() {
    static const std::map<std::string, std::string> value{
        {"attention", "shifter/regions/cuda/qwen/attention-v1"},
        {"gdn", "shifter/regions/cuda/qwen/gdn-v1"},
        {"dense_mlp", "shifter/regions/cuda/swiglu-v1"},
        {"routed_mlp", "shifter/regions/cuda/routed-swiglu-v1"}};
    return value;
}
inline const std::map<std::string, std::string> &projection_components() {
    static const std::map<std::string, std::string> value{
        {"linear", "shifter/kernels/cuda/linear-v1"},
        {"linear_add", "shifter/kernels/cuda/linear-add-v1"},
        {"swiglu", "shifter/kernels/cuda/swiglu-v1"},
        {"norm_swiglu", "shifter/kernels/cuda/norm-swiglu-v1"}};
    return value;
}
} // namespace shifter::recipes::qwen35
