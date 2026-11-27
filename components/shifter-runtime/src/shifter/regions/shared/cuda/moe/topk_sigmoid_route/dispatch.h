#pragma once
#include "shifter/native/include/shifter_native/ops/moe.h"

namespace shifter_native::ops::detail::moe_sigmoid {
void launch(const Tensor&, const Weight&, const Tensor&, ExpertRoutes&, const SigmoidRouteProfile&,
            float* scores, cudaStream_t);
}
