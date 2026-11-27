// SPDX-License-Identifier: Apache-2.0
#pragma once

// Internal ABI between the CUDA backend and its optional SM120 module.
struct TripleOperands {
    const unsigned char *activation[3];
    const unsigned char *weight[3];
    const float *base_scale, *correction_scale, *weight_sum_scale, *output_scale;
    int full_k, group_k, weight_radix, activation_radix, correction_radix, output_stride;
};
using TripleGemm = int (*)(TripleOperands, float *, int, int, void *);
