# Native API

We expose the native API through the C ABI in `<shifter_quant/shifter_quant.h>`
and keep C++ exceptions on the implementation side of that boundary.
Reference operations are synchronous. CUDA device operations are asynchronous
on the supplied stream. Calls on independent buffers can run concurrently;
callers must synchronize concurrent mutation of shared buffers.

## Descriptors and buffers

Initialize `shq_codec_info.struct_size` and `shq_matrix_view.struct_size` to the
size of the corresponding structure. An incompatible structure size is rejected.
Reserved fields in returned codec information are zero. Descriptors borrow their
buffers; the library does not retain them after a call or take ownership.

Shapes and counts use `size_t` and count elements unless the field is named
`bytes`. Inputs must have exact declared extents. Output counts are capacities;
only the required prefix is written. All pointer arguments must address valid,
properly aligned buffers of the declared extent. C APIs cannot validate the
actual allocation behind a caller-supplied pointer.

Sizes are checked for arithmetic overflow before indexing. Zero dimensions,
partial integer blocks, missing companions and unsupported codecs are rejected.
Codec packing/reconstruction performs no dynamic allocation. H512 and full
weight dequantization use temporary host memory proportional to the matrix size.

## Functions

| Function | Result |
|---|---|
| `shq_version`, `shq_abi_version` | Library and ABI identities |
| `shq_status_string` | Static diagnostic text for a status; do not free |
| `shq_make_codec`, `shq_get_format` | Construct/inspect immutable parameterized formats |
| `shq_get_codec_info` | Codec name, widths, block geometry and portable type ID |
| `shq_packed_size` | Validated packed byte extent for a matrix |
| `shq_pack` | Pack fitted integer bases and grouped fields; no floating-point fitting |
| `shq_unpack` | Recover exact base codes and grouped fields |
| `shq_decode_i8` | Reconstruct integer operands, leaving scales and rotation unapplied |
| `shq_h512_f32` | Forward or inverse signed normalized H512 |
| `shq_validate_matrix` | Validate numerical geometry/companions without full matrix reconstruction |
| `shq_dequantize_f32` | Reconstruct FP32 weights in the original tensor basis |

See the [numerical contract](numerical-contract.md) for the exact transformations.
The status code distinguishes invalid arguments, unsupported codecs, insufficient
output capacity, out-of-range codes, size overflow, non-finite arithmetic and
allocation failure. Portable reference outputs are unchanged on failure. CUDA errors may occur after
work has been enqueued; synchronize the stream before reusing affected resources.

Inputs and written outputs must not overlap for packing, unpacking, integer
decoding or dequantization. Unpacking's base and group destinations must be
disjoint. H512 permits exact input/output aliasing, but not partial overlap or
an output that overlaps signs. Dequantization also rejects output overlapping
its matrix descriptor, segment records or companions.

Keep compiler floating-point reassociation/fast-math disabled when building the
numerical reference. Finite FP32 input values are required by H512; intermediate
overflow can still produce a non-finite result and is reported without committing
partial output. A successful call provides a numerical result, not a guarantee
that inverse transformation recovers the pre-quantization weights.

## Python tensors and fitting

`Format.sq(bits, group, append, shift)` and `Format.shi(bits, group,
correction_bits=...)` construct descriptors. `Format.as_dict()` emits the full
resolved numerical contract; `Format.from_dict()` validates it. Short names such
as `SQ3_G16_A2S2` and `SHI3_G8` are accepted alongside descriptors and presets.
SHI defaults to a signed correction whose width equals the base width, capped at four bits; its
`clamp="auto"` resolves to INT8 saturation only when necessary. Explicit parameters
remain available. Use the resolved descriptor when exchanging numerical data.

`quantize(array, format, rotation=True, device="auto")` performs a weight-only
fit of grouped codes and BF16 channel scales. `device="cpu"` selects the portable
reference; `"cuda"` or `"cuda:<ordinal>"` selects the GPU fitter. Numerical fitting
is not guaranteed identical across implementations. No calibration data is used.
`QuantizedTensor.from_codes` packs already-fitted codes without refitting them.

Tensors own their buffers. `.codes()` recovers base/group fields,
`.decode_operands()` reconstructs INT8 values and `.dequantize(dtype)` produces
ordinary floating-point arrays. `.copy()` owns independent buffers; `.reshape()`
preserves the last dimension and element count. NumPy arithmetic dequantizes to
ordinary arrays; in-place operations explicitly requantize the destination.

Tensor construction consumes explicit in-memory code buffers and numerical
companions. Persistence and model-artifact integration belong to the application;
no file reader or writer is part of the library API.

## CUDA plans

`cuda.Linear(weights, activation="a8")` prepares a device-resident plan. A16 uses
BF16 on SM80+ or FP16 on SM75; A8 uses INT8 operands with INT32 accumulation.
Optional A8 `protection_cap` protects the largest eligible values above 6×RMS.
A4 SHI profiles can select `passes=1`, `2` or `3`. The default is 2P for SHI2
and 3P for SHI3/SHI4. SQ2-G8A3S1 supports 2P. See
[compute profiles](compute-profiles.md). `implementation="int8"` forces widening;
`"e0m3"` requires the qualified specialization; `"auto"` selects a compatible
implementation. It does not change the selected activation profile.

The NumPy call is a synchronous convenience that includes transfers. For engine
integration use caller-owned device input, output and scratch with `run_device`
or `shq_cuda_run`; all pointers must belong to the plan device. Query scratch
with `workspace_bytes(tokens)` / `shq_cuda_workspace_size`. Keep scratch, input,
output and the plan alive until the stream completes. Calls on one plan must be
externally serialized. A plan owns its prepared weights; destroying it invalidates
its handles. Separate plans can execute independently.

## Compatibility, preparation and streams

`cuda.capabilities(format, rows, columns, device=0)` / `shq_cuda_query` inspect
format, geometry and device support without uploading weights. They report A4
pass availability, A8/A16 support and a reason when execution is unavailable.
Specialization eligibility describes the device/geometry; plan creation also
checks the installed binary and instruction behavior before selecting E0M3.

SHI A4 plans prepare their immutable packed operands once. They retain prepared
operands in place of the original packed device copy. `resident_bytes` reports
these retained buffers; `workspace_bytes(tokens)` reports separate per-call
scratch. Weight packing is not repeated by warm A4 calls. The widening fallback
may still need expanded INT8 scratch for its BLAS products.

A8/A16 calls of up to four tokens use direct compact-weight contractions by
default. Larger calls use BLAS with bounded token tiling. `execution(tokens)` /
`shq_cuda_execution` identify the actual route. `implementation="blas"` forces
the reference BLAS route, and `"compact"` requires a call of at most four tokens.
These overrides preserve the selected A8/A16 activation policy.

Device calls reject misaligned input/output/workspace and overlapping written
buffers. Workspace requires 256-byte alignment. CUDA entry points operating on a
plan preserve the caller's current device. `DeviceBuffer(nbytes, device=ordinal)`
allocates on a specified device without changing the caller's selection.

Warm the plan outside capture before capturing `run_device` on a non-default
stream. Keep the plan and all input, output and scratch allocations alive until
the captured graph has finished using them. Plan creation/preparation, host
convenience calls and device allocation are not graph-capturable operations.

Fitting iterations are 0–64. `chunk_rows` bounds CPU reference scratch; the CUDA
fitter operates on the tensor as one fitting domain. Immutable tensor structure
(codec, format and shape) can be changed by constructing a new tensor or using
`.reshape()`, while numerical buffers remain explicitly validated on access.

`tensor.validate()` / `shq_validate_matrix` validate descriptors, companions and
padding without allocating a reconstructed matrix. Conservative finite-arithmetic
bounds cover normal scales. Extreme scales use exact row-wise reference checks,
so valid zero weights are not rejected merely because a worst-case bound is large.
CUDA plan construction and tensor construction use this validation path.

## Explicit phased CUDA plans

`cuda.Linear(weights, activation="a4", phased=True)` prepares the requested SHI
A4 product count and retains the same packed weights for explicit A8 and A16
execution. An A8 or A16 phased plan supports A8 and A16, without preparing A4.
The `implementation` option must be `"auto"`. This does not choose token-count
thresholds or change activation precision automatically.

Pass `activation="a8"`, `"a16"`, or the prepared `"a4"` to `workspace_bytes`,
`execution`, and `run_device`. Query each selected phase and allocate the maximum
scratch requirement when reusing one workspace. The synchronous NumPy call uses
the plan's original activation setting. A4 clipping factors apply only to A4;
A8 execution from an A4 phased plan uses unclipped per-token peaks. An A8 phased
plan retains its specified A8 clipping and protection policy.

The C equivalents are `shq_cuda_create_phased`, `shq_cuda_workspace_size_for`,
`shq_cuda_execution_for`, and `shq_cuda_run_for`. Existing fixed-plan functions
retain their behavior. Explicit requests unsupported by a plan return
`SHQ_UNSUPPORTED`; a fixed plan cannot silently change precision. Phase calls
share immutable packed weights, scales and transforms. A4 additionally owns its
prepared operand planes, included in `resident_bytes`. No phase call allocates
another weight copy. Calls on a plan remain externally serialized; inputs,
outputs and scratch must remain alive until the caller stream completes.
