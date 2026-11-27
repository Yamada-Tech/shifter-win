// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "shifter/regions/shifter/qwen3_5/cuda/attention.h"
#include "shifter/regions/shared/cuda/dense_mlp.h"
#include "shifter/regions/shifter/qwen3_5/cuda/gdn.h"
#include "shifter/regions/shared/cuda/moe_execution.h"

namespace shifter_native::models::qwen3_5::execution {
// Prepared composition. Each entry retains its own workspace/profile validation;
// the model program controls topology and state flow, not implementation choice.
struct RegionBindings {
    ops::ProjectionKernels projections;
    decltype(&attention_projection) attention = &attention_projection;
    decltype(&gdn_norm_control) gdn_control = &gdn_norm_control;
    decltype(&gdn_projection) gdn_prefill = &gdn_projection;
    decltype(&gdn_projection_update) gdn_update = &gdn_projection_update;
    decltype(&gdn_projection_record) gdn_record = &gdn_projection_record;
    decltype(&dense_mlp) dense = &dense_mlp;
    decltype(&moe::execute) routed = &moe::execute;
};
inline const RegionBindings& default_regions() {
    static const RegionBindings value;
    return value;
}
}
