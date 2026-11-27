target_sources(shifter_native_ops_non_rdc PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/normalization/rmsnorm/paired_concat.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/normalization/rmsnorm/residual_add.cu")

target_sources(shifter_native_ops PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/normalization/rmsnorm/paired_concat.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/normalization/rmsnorm/residual_add.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/normalization/rmsnorm/pack_tail.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/normalization/rmsnorm/rmsnorm.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/normalization/rmsnorm/operands.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/normalization/rmsnorm/dispatch.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/normalization/rmsnorm/launch.cu")
