target_sources(shifter_native_ops PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/indexing/indexing.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/indexing/features.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/indexing/batch_columns.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/indexing/gather.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/indexing/state_fields.cu"
)
