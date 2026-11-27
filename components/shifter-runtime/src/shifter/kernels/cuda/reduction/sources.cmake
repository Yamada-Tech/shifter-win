target_sources(shifter_native_ops PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/reduction/vocabulary_logprobs.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/reduction/argmax.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/reduction/target_logprobs.cu"
)
