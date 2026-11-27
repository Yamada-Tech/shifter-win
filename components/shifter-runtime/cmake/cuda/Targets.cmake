# Internal headers are private to each compile owner. External headers come from
# the dependency targets (or a component-local include for bundled C sources).
function(shifter_native_internal_includes target)
  target_include_directories(${target} PRIVATE
    ${SHIFTER_SOURCE_ROOT}/src
    ${SHIFTER_SOURCE_ROOT}/third_party
    ${PROJECT_BINARY_DIR}/generated)
endfunction()

function(shifter_cuda_library target)
  set_target_properties(${target} PROPERTIES
    CUDA_ARCHITECTURES "${SHIFTER_NATIVE_CUDA_ARCHITECTURE}"
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON)
  target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
endfunction()

function(shifter_cuda_non_rdc_archive target)
  set_target_properties(${target} PROPERTIES
    CUDA_ARCHITECTURES "${SHIFTER_NATIVE_CUDA_ARCHITECTURE}"
    POSITION_INDEPENDENT_CODE ON
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RESOLVE_DEVICE_SYMBOLS OFF)
  target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
endfunction()
