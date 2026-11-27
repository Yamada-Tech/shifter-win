#pragma once

#include "shifter/native/include/shifter_native/ops/context_kv_materialize.h"

namespace shifter_native::ops::detail {

struct ContextKVMaterializeImplementation {
    void (*launch)(const Tensor& context, const Tensor& positions, const Tensor& counts,
                   const std::array<ContextKVMaterializeLayerView, kContextKVMaterializeLayers>&,
                   ContextKVMaterializeExecutionEnvelope, const Tensor& key_scratch,
                   cudaStream_t stream);
    bool key_scratch;
};

// Columns count the envelope's live prefix capacity across requests, not physical padding.
ContextKVMaterializeImplementation select_context_kv_materialize(std::int32_t columns);

} // namespace shifter_native::ops::detail
