#pragma once
// Integer-code adaptation of NInfer's FP8 A16 SIMT row-warp contraction.
// Output/epilogue policies are the native projection, residual, SwiGLU and GDN
// policies. Input-channel multiplication rounds once to BF16, before the dot.
#include "shifter_quant/cuda/packed_a16.cuh"
#include "shifter/recipes/types/cuda/native/core/weight.h"
#include "shifter/recipes/types/cuda/native/core/tensor.h"
#include "shifter/kernels/cuda/common/cuda/reduce.cuh"
#include "shifter/kernels/cuda/linear/common/epilogue.cuh"
#include "shifter/kernels/cuda/linear/swiglu/paired_output.cuh"
#include "shifter/kernels/cuda/common/quant/channel_int.cuh"
#include <cuda_bf16.h>

namespace shifter_native::ops::detail {
inline PquantOperands pquant_operands(const Tensor& x, const Weight& w, const float* rotated=nullptr) {
    return {static_cast<const __nv_bfloat16*>(x.data), rotated,
            static_cast<const unsigned char*>(w.qdata),static_cast<const unsigned char*>(w.qhigh),
            static_cast<const __nv_bfloat16*>(w.scales),w.n,w.k,x.ne[1],static_cast<const __nv_bfloat16*>(w.a4_correction_scales),static_cast<const __nv_bfloat16*>(w.a4_offsets),w.qtype==QType::PQ_INT4_G8_INT4_BF16};
}
} // namespace shifter_native::ops::detail
