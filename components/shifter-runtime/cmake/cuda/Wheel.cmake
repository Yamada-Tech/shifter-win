# Wheels use NVIDIA's runtime packages when installed next to Shifter. The
# normal system loader paths still work for machine-wide CUDA installations.
set(wheel_root "$ORIGIN/..")
if(SHIFTER_STAGE_BLACKWELL_WHEEL)
  set(wheel_root "$ORIGIN/../..")
endif()
list(APPEND CMAKE_INSTALL_RPATH
  "${wheel_root}/nvidia/cu${SHIFTER_CUDA_TOOLKIT_MAJOR}/lib"
  "${wheel_root}/nvidia/cuda_runtime/lib"
  "${wheel_root}/nvidia/cublas/lib")
set_target_properties(shifter_native_core shifter_native_cpu shifter_native_ops
  shifter_native_pquant_e0 PROPERTIES INSTALL_RPATH "${CMAKE_INSTALL_RPATH}")
