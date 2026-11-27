target_sources(shifter_native_ops PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/kv_cache/context_materialize/context_kv_materialize.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/kv_cache/context_materialize/dispatch.cu"
)
