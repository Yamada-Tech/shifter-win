# Component-owned build targets.
add_subdirectory("${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/cuda/native/core" "${PROJECT_BINARY_DIR}/core")
add_subdirectory("${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/cuda/native/distributed" "${PROJECT_BINARY_DIR}/deployment")
add_subdirectory("${SHIFTER_SOURCE_ROOT}/src/shifter/weights/native" "${PROJECT_BINARY_DIR}/artifact")
add_subdirectory("${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda" "${PROJECT_BINARY_DIR}/kernels")
add_subdirectory("${SHIFTER_SOURCE_ROOT}/src/shifter/processing/native" "${PROJECT_BINARY_DIR}/text")
add_subdirectory("${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shared/native" "${PROJECT_BINARY_DIR}/models")
add_subdirectory("${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/cuda/native/runtime" "${PROJECT_BINARY_DIR}/runtime")
