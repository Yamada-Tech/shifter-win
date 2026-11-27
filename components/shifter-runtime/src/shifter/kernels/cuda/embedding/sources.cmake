target_sources(shifter_native_ops PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/embedding/embedding.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/embedding/interpolate_add.cu"
)
