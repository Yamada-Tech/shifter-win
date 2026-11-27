# Qwen3.5 native CUDA recipe

We implement Qwen3.5 dense and MoE execution in a native C++ recipe.
It owns model preparation and mathematical state, and accepts token batches and
explicit speculative transactions. Request scheduling, sampling policy, stopping
and streaming belong to the engine.

## Execution structure

```text
token IDs
  -> token embedding
  -> decoder blocks
       RMSNorm
       -> full attention OR gated delta network
       -> residual addition
       RMSNorm
       -> dense SwiGLU OR routed experts + shared expert
       -> residual addition
  -> final RMSNorm
  -> LM-head projection for selected output rows
```

Full attention projects Q/K/V and the output gate, applies Q/K normalization and
RoPE, appends/reads KV, runs causal attention, applies the gate and adds the output
projection to the residual. GDN projects recurrent controls and Q/K/V/Z, performs
causal convolution and gated-delta state updates, then normalizes/gates/projects
the result. Dense MLP and routed expert computations retain their native fusion
and numerical boundaries.

The model program selects these operations from the artifact's topology. Shape,
codec and hardware dispatch stay inside the selected numerical implementations.
The dense and MoE models share compatible attention/GDN components; their FFN
variants differ explicitly in the model program.

## Source map

| Part | Source |
|---|---|
| Public C++ settings, batches/results and lifecycle | `cuda.h` |
| Preparation, compiled composition, state ownership, graph execution and transactions | `cuda.cpp` |
| Native region and projection component identities | `components.h` |
| Decoder topology and attention/GDN/MLP stage dataflow | `native/execution/text.cpp` |
| Dense MLP composition | `../../../regions/shared/cuda/dense_mlp.cpp` |
| Attention/GDN projection regions | `../../../regions/shifter/qwen3_5/cuda/attention.cpp`, `../../../regions/shifter/qwen3_5/cuda/gdn.cpp` |
| MoE routing/expert/reduction region | `../../../regions/shared/cuda/moe_execution.cpp` |
| MTP conditioning, proposal and verification mathematics | `native/execution/mtp.cpp` |

Paths into the mathematical implementation are relative to this folder. The
public Python binding performs type/array conversion and releases the GIL around
native work; it contains no model traversal or component composition. The recipe
library itself includes no Python, NumPy or Torch headers and can be linked by a
C++ caller.

## Preparation and execution contract

Construct `RecipeOptions`, resolve the requested architecture and numerical
settings, then construct `PreparedRecipe` from a prepared backend artifact.
Preparation validates settings and architecture, materializes weights, prepares
library operands, allocates bounded scratch/KV/recurrent storage, binds native
regions and kernels, and prepares SHI companions before returning readiness.
Portable-model reading and cache conversion remain engine artifact adapters.

`reserve`/`release` manage mathematical sequence slots. `execute` advances token
positions and returns selected score rows, either as host FP32 values or into a
caller-provided BF16 device buffer. `draft`, `verify`, `commit` and `abort` expose
the MTP transaction; `commit` receives the accepted prefix length chosen by the
engine. Rejected speculative state is not committed. Calls on one prepared recipe
must be externally serialized. `close` synchronizes and releases owned resources;
it is idempotent.

The positional `BatchProgram` Python constructor remains available for narrow
operator/reference diagnostics. Normal engine preparation uses the typed C++
recipe constructor, which performs composition before execution is exposed.
