add_library(shifter_native_cpu SHARED
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/cuda/native/core/cpu/system.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/cuda/native/core/cpu/task_pool.cpp"
)
shifter_native_internal_includes(shifter_native_cpu)
target_link_libraries(shifter_native_cpu PRIVATE Threads::Threads)
if(WIN32)
  # MSVC does not emit an import library for a DLL without exports, which
  # breaks targets linking shifter_native_cpu (LNK1181). Export symbols
  # automatically on Windows only; no effect on Linux builds.
  set_target_properties(shifter_native_cpu PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
endif()

add_library(shifter_native_core SHARED
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/cuda/native/core/arena.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/cuda/native/core/buffer.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/cuda/native/core/buffer.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/cuda/native/core/memory.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/cuda/native/core/transfer.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/cuda/native/core/transfer.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/cuda/native/core/device.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/cuda/native/core/device_memory.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/cuda/native/core/dtype.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/cuda/native/core/nf4.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/cuda/native/core/gdn_replay_records.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/cuda/native/core/kda_replay_records.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/cuda/native/core/cyclic_kv_cache.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/cuda/native/core/context_pool.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/cuda/native/core/paged_kv_cache.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/cuda/native/core/paged_kv_geometry.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/cuda/native/core/linear_attention_state.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/cuda/native/core/state_image.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/cuda/native/core/layout.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/cuda/native/core/tensor.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/cuda/native/core/quant_library.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/cuda/native/core/weight_view.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/cuda/native/core/weight_bank.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/cuda/native/core/decode_graph.cpp"
)
shifter_native_internal_includes(shifter_native_core)
shifter_cuda_library(shifter_native_core)
target_link_libraries(shifter_native_core PUBLIC shifter_native_cpu CUDA::cudart CUDA::nvtx3 Threads::Threads)
target_link_libraries(shifter_native_core PRIVATE shifter_native_host)
if(WIN32)
  # Same as shifter_native_cpu: without exports MSVC emits no import library,
  # so downstream targets (shifter_native_pquant_e0) fail with LNK1181.
  set_target_properties(shifter_native_core PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
endif()
