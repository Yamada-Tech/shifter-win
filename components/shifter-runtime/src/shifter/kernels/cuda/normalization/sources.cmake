target_sources(shifter_native_ops PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/normalization/l2norm.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/normalization/layer_norm.cu"
)

include("${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/normalization/rmsnorm/sources.cmake")
