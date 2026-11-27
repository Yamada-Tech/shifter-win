target_sources(shifter_native_ops PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/sequence/causal_pairs.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/sequence/autoregressive_round.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/sequence/masked_block.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/sequence/ragged_prefix.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/sequence/verify.cu"
)
