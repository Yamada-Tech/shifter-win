// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cublas_v2.h>

namespace shifter_native::ops::detail::packed_blas {

// Handle, stream, and workspace binding are supplied by the caller.
inline cublasStatus_t bf16_gemm(cublasHandle_t handle, const void* weight, const void* input,
                               void* output, cudaDataType_t output_type,
                               int rows, int columns, int tokens, int output_stride) {
    const float alpha = 1.f, beta = 0.f;
    return cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, rows, tokens, columns, &alpha,
                        weight, CUDA_R_16BF, columns, input, CUDA_R_16BF, columns,
                        &beta, output, output_type, output_stride, CUBLAS_COMPUTE_32F,
                        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

} // namespace shifter_native::ops::detail::packed_blas
