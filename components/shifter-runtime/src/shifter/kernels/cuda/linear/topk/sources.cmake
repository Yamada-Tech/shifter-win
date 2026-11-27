target_sources(shifter_native_ops PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/topk/dispatch.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/topk/linear_topk.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/topk/operands.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/topk/merge.cu"
)

target_sources(shifter_native_ops PRIVATE "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/topk/pquant/sliced.cu")
