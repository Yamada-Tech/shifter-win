#pragma once

#include "shifter/recipes/types/cuda/native/core/decode_graph.h"
#include "shifter/recipes/shared/native/common/parallel_execution.h"
#include "shifter/recipes/shared/native/common/graph_preparation.h"

namespace shifter_native::models {

struct GraphSegment {
    CommunicationWork communication;
    DecodeGraphDefinition definition;
    DecodeGraphExecutable executable;

    void prepare(CudaExecutionView, const std::function<void()>&, ParallelExecution* = nullptr);
    void launch(CudaExecutionView, ParallelExecution* = nullptr);
};

} // namespace shifter_native::models
