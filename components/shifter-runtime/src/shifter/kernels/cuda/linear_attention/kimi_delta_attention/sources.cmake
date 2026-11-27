target_sources(shifter_native_ops PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear_attention/kimi_delta_attention/input_conv/input_conv.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear_attention/kimi_delta_attention/chunked/prepare.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear_attention/kimi_delta_attention/chunked/recurrence.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear_attention/kimi_delta_attention/kimi_delta_attention.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear_attention/kimi_delta_attention/operands.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear_attention/kimi_delta_attention/replay/fold.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear_attention/kimi_delta_attention/replay/fold.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear_attention/kimi_delta_attention/plan.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear_attention/kimi_delta_attention/recurrent.cu"
)

target_sources(shifter_native_ops PRIVATE "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear_attention/kimi_delta_attention/${SHIFTER_NATIVE_TARGET}/select.cpp")

if(SHIFTER_NATIVE_TARGET STREQUAL "dgx_spark")
  target_sources(shifter_native_ops_non_rdc PRIVATE "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear_attention/kimi_delta_attention/dgx_spark/input_conv.cu")
else()
  target_sources(shifter_native_ops PRIVATE "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear_attention/kimi_delta_attention/input_conv/launch.cu")
endif()
