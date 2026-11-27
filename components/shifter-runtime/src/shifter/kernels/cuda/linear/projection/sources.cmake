target_sources(shifter_native_ops PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/projection/linear.cpp"
)

include("${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/projection/bf16/sources.cmake")
