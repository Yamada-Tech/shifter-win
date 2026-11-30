cmake_minimum_required(VERSION 3.28)
project(Shifter LANGUAGES C CXX)

set(cuda_default OFF)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux"
   AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|aarch64|arm64)$")
  set(cuda_default ON)
endif()
option(SHIFTER_BUILD_CUDA "Build CUDA serving and quantization" ${cuda_default})
if(DEFINED SHIFTER_WHEEL_CUDA AND
   ((SHIFTER_BUILD_CUDA AND NOT SHIFTER_WHEEL_CUDA) OR
    (SHIFTER_WHEEL_CUDA AND NOT SHIFTER_BUILD_CUDA)))
  message(FATAL_ERROR "Shifter's CUDA build setting must match the wheel dependencies.")
endif()
if(SHIFTER_BUILD_CUDA)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "80" CACHE STRING "CUDA architectures for Shifter")
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit 13.2 REQUIRED)
  if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL 14)
    message(FATAL_ERROR "The combined CUDA package requires CUDA Toolkit 13.2 or later in the 13.x series.")
  endif()
endif()

if(MSVC)
  # nvtx3 (nvtxDetail/nvtxImpl.h) includes <windows.h>, whose min/max macros
  # break std::numeric_limits<...>::max(); suppress them project-wide.
  add_compile_definitions(NOMINMAX)
  # Keep UTF-8 sources independent of the system code page, report an accurate
  # __cplusplus, allow the large instantiation objects, and make nvcc/MSVC use the
  # same preprocessor as the host compiler (CCCL requires it). nvcc receives the
  # same settings through its host-compiler option so both passes agree.
  add_compile_options(
    $<$<COMPILE_LANGUAGE:C,CXX>:/utf-8>
    $<$<COMPILE_LANGUAGE:C,CXX>:/Zc:preprocessor>
    $<$<COMPILE_LANGUAGE:CXX>:/Zc:__cplusplus>
    $<$<COMPILE_LANGUAGE:CXX>:/bigobj>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:__cplusplus>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
endif()

set(BUILD_TESTING OFF)
set(BUILD_SHARED_LIBS ON)
set(SHIFTER_QUANT_BUILD_EXAMPLES OFF)
set(SHIFTER_QUANT_ENABLE_CUDA "${SHIFTER_BUILD_CUDA}")
set(SHIFTER_QUANT_PYTHON_WHEEL ON)
# Keep the extra Blackwell binary out of generic and pre-Blackwell builds.
if(NOT "120a" IN_LIST CMAKE_CUDA_ARCHITECTURES
   AND NOT "120a-real" IN_LIST CMAKE_CUDA_ARCHITECTURES)
  set(SHIFTER_QUANT_ENABLE_E0M3 OFF)
endif()
add_subdirectory(components/shifter-quant)
add_subdirectory(components/shifter-runtime)

add_dependencies(shifter_package shifter_quant)
if(TARGET shifter_quant_e0m3)
  add_dependencies(shifter_package shifter_quant_e0m3)
endif()
