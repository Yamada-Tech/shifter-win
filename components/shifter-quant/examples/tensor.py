# SPDX-License-Identifier: Apache-2.0
"""Quantize, inspect and reconstruct in-memory tensors."""

import numpy as np
import shifter_quant as sq

weights = np.random.default_rng(1).normal(size=(8, 512)).astype(np.float32)
for fmt in (sq.Format.sq(3, group=16, append=2, shift=2), sq.Format.shi(4, group=8)):
    tensor = sq.quantize(weights, fmt)
    q, groups = tensor.codes()
    recovered = sq.QuantizedTensor.from_codes(
        q,
        groups,
        fmt,
        scale_out=tensor.scale_out,
        scale_in=tensor.scale_in,
        segments=tensor.segments,
        signs=tensor.signs,
        scale_words=True,
    )
    np.testing.assert_array_equal(recovered.data, tensor.data)
    np.testing.assert_array_equal(recovered.dequantize(), tensor.dequantize())
    relative_error = np.linalg.norm(tensor.dequantize() - weights) / np.linalg.norm(
        weights
    )
    print(
        f"{fmt.name}: relative weight error {relative_error:.6f}, {tensor.data.nbytes} packed bytes"
    )
