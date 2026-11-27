#pragma once

#include "shifter/recipes/shared/native/common/moe/weights.h"
#include "shifter/recipes/shifter/qwen3_5/native/weights.h"
#include "shifter/recipes/shared/native/common/bindings.h"

namespace shifter_native::models::qwen3_5 {

[[nodiscard]] std::vector<moe::BankDescription>
describe_expert_weights(const artifact::Reader&, ModelWeights&, std::span<const PendingWeight>);

} // namespace shifter_native::models::qwen3_5
