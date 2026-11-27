#pragma once
#include "shifter/kernels/cuda/linear/pquant/dispatch.h"
namespace shifter_native::ops::detail {
bool pquant_rmsnorm_swiglu(const Tensor&,const Tensor&,float,const Weight&,Tensor&,MemoryArena&,cudaStream_t,bool);
}
