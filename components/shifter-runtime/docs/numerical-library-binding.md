# Numerical library binding

We use `shifter-quant` for parameterized SQ/SHI numerical operands. In the
engine, we handle model traversal, attention, recurrent state, and request
scheduling. A library projection plan owns mathematical operands and runs
on the model's CUDA stream.

The numerical adapter supports explicit A4, A8 and A16 phases. A phased plan
shares canonical packed weights and channel companions; an A4 plan additionally
owns the prepared planes required by its selected one-, two- or three-product
implementation. Phase selection does not refit weights or change the declared
clipping factors. A4 clipping is not silently applied to A8.

## Backend preparation

`weights.adapters.native_artifact.library.encode` accepts a validated
`shifter_quant.QuantizedTensor` and produces an engine cache payload. Its format
identifier carries the complete library codec selector. The payload retains:

- Canonical packed codes, without a second encoder or decoder.
- Exact BF16 output- and input-channel scales.
- Scale segment relationships, represented as aligned row panels.
- Optional explicit signed H512 transform words.
- Per-segment static clipping and explicit activation dispatch thresholds.
- SHI product count and A8 protection cap.

This is a private engine cache representation, not a new portable format or a
change to published model artifacts. Frozen portable model adapters keep their
existing contracts and optimized native bindings.

`replace_projection_parents` can prepare complete tensor-parent replacements in
an existing cache. It preserves model components, resources, parameter bindings
and logical row slices. It rejects unknown parents and changed logical shapes;
it does not quantize source weights. Its source cache is never modified.

Current library-backed parent layouts require row counts divisible by 128,
columns divisible by 512, and scale-segment boundaries divisible by 128. Row
views preserve the parent's K dimension. These are engine preparation constraints,
not restrictions on the portable numerical format. Encoded gathers are rejected.

## Ownership and execution

A prepared model owns its library plans. One model-wide scratch allocation and
one FP32 result allocation are reused serially on its execution stream. Projection
output conversion, residual addition, splitting and SwiGLU use native CUDA
regions. Calls do not allocate or upload weights during graph replay.

The loaded numerical library must expose ABI 3 and the phased CUDA APIs. The
engine opens the exact library already imported by the Python dependency; model
artifacts cannot supply executable library paths. The ABI is checked before
preparing a generic tensor.

Memory reporting separates `library_weights_bytes` and
`library_workspace_bytes` from native artifact storage. Host cache backing is
retained for the lifetime of its views. The engine does not promise concurrent
execution of a single model's shared projection scratch on different streams.

Generic routed-expert binding and encoded gathers require separate qualification.
The optimized SQ4 dense and MoE artifact paths do not depend on these generic
paths. Numerical-library matrix support alone does not establish model coverage.
