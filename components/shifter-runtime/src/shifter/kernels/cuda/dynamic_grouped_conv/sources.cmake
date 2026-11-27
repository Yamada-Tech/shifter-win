target_sources(shifter_native_ops PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/dynamic_grouped_conv/operands.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/dynamic_grouped_conv/prepare/prepare.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/dynamic_grouped_conv/prepare/launch.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/dynamic_grouped_conv/add/add.cpp")
