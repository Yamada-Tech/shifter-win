find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)
if(SHIFTER_NATIVE_ENABLE_DISTRIBUTED)
  find_path(NCCL_INCLUDE_DIR nccl.h REQUIRED)
  find_library(NCCL_LIBRARY NAMES nccl REQUIRED)
  add_library(shifter_native::nccl UNKNOWN IMPORTED GLOBAL)
  set_target_properties(shifter_native::nccl PROPERTIES
    IMPORTED_LOCATION "${NCCL_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${NCCL_INCLUDE_DIR}")
endif()

# Repository-pinned header dependencies. No configure-time downloads.
add_library(shifter_native::json INTERFACE IMPORTED GLOBAL)
target_include_directories(shifter_native::json INTERFACE
  ${SHIFTER_SOURCE_ROOT}/third_party)
