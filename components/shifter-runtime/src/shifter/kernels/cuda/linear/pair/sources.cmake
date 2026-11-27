target_sources(shifter_native_ops PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/pair/bf16/launch.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/pair/dispatch.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/pair/linear_pair.cpp"
)
