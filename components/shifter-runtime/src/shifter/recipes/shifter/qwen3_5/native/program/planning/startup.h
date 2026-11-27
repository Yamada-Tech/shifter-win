#pragma once

#include "shifter/recipes/shared/native/common/qwen/vision/vision.h"
#include "shifter/recipes/shifter/qwen3_5/native/planning.h"

#include "shifter/recipes/types/cuda/native/core/cyclic_kv_cache.h"
#include "shifter/recipes/types/cuda/native/core/dtype.h"
#include "shifter/recipes/types/cuda/native/core/gdn_replay_records.h"
#include "shifter/recipes/types/cuda/native/core/layout.h"
#include "shifter/recipes/types/cuda/native/core/tensor.h"
#include "shifter/recipes/shifter/qwen3_5/native/state/decoder_state.h"
#include "shifter/recipes/shifter/qwen3_5/native/program/resources.h"
#include "shifter/recipes/shifter/qwen3_5/native/state/state_image.h"
#include "shifter/recipes/shared/native/load_options.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>

namespace shifter_native::models::qwen3_5::detail {

inline constexpr std::uint32_t kCausalScoreTile = 1024;

struct SequencePlanningInputs {
    std::shared_ptr<const execution::ModelProfile> profile;
    std::uint32_t capacity                 = 0;
    std::uint32_t max_concurrency          = 1;
    std::uint32_t prefill_chunk            = 0;
    std::uint32_t draft_window             = 0;
    SpeculativeBackend speculative_backend = SpeculativeBackend::None;
    KvCacheStorage kv_storage              = KvCacheStorage::BFloat16;
    ProposalHead proposal_head             = ProposalHead::Full;
    models::LoadOptions features;
    bool gpu_timing                   = false;
    bool use_cuda_graph               = true;
    bool causal_scoring               = false;
    std::int32_t multiprocessor_count = 0;
    ContextCacheOptions context_cache;
    std::size_t vision_memory_budget_bytes = 0;
    std::optional<std::size_t> output_workspace_bytes;
};

struct SequencePlanImpl {
    std::shared_ptr<const execution::ModelProfile> profile;
    std::uint32_t capacity                 = 0;
    std::size_t context_bytes              = 0;
    std::size_t context_metadata_bytes     = 0;
    std::uint32_t max_concurrency          = 1;
    std::uint32_t prefill_chunk            = 0;
    std::uint32_t draft_window             = 0;
    SpeculativeBackend speculative_backend = SpeculativeBackend::None;
    KvCacheStorage kv_storage              = KvCacheStorage::BFloat16;
    ProposalHead proposal_head             = ProposalHead::Full;
    models::LoadOptions features;
    bool gpu_timing                   = false;
    bool use_cuda_graph               = true;
    bool causal_scoring               = false;
    std::int32_t multiprocessor_count = 0;
    ContextCacheOptions context_cache;
    std::size_t vision_memory_budget_bytes = 0;
    std::optional<std::size_t> output_workspace_bytes;
    ResourceLayout persistent;
    WorkspaceSpec workspace;
    std::size_t device_reservation_bytes = 0;
};

struct SequencePlannerImpl {
    SequencePlanningInputs inputs;
    runtime::ContextCapacityPlan capacity_plan;
    std::unique_ptr<SequencePlanImpl> minimum;
};

[[nodiscard]] std::unique_ptr<qwen3_5::detail::SequencePlannerImpl>
make_sequence_planner_impl(std::shared_ptr<const execution::ModelProfile> profile,
                           DeviceContext& device, const EngineOptions& options,
                           std::optional<std::size_t> output_workspace_bytes = std::nullopt);
[[nodiscard]] std::unique_ptr<SequencePlanImpl>
finalize_sequence_plan_impl(std::unique_ptr<qwen3_5::detail::SequencePlannerImpl> planner,
                            runtime::ContextCapacity capacity);

} // namespace shifter_native::models::qwen3_5::detail
