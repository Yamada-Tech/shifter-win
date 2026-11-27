#pragma once
#include <cuda_fp8.h>
#include <cuda_bf16.h>
#include <cstdint>
#include "shifter/kernels/cuda/common/cuda/reduce.cuh"
namespace shifter_native::ops::detail {
__device__ inline float row_fp8_value(unsigned char bits){__nv_fp8_e4m3 v;v.__x=bits;return float(v);}
template<class Value>
__device__ inline void row_fp8_quantize(Value value,int k,unsigned char* codes,float* scales,int row){
 __shared__ float peaks[8],scale;
 const int tid=threadIdx.x,lane=tid&31;float peak=0;
 for(int c=tid;c<k;c+=256)peak=fmaxf(peak,fabsf(value(c)));
 peak=common::warp_max(peak);if(!lane)peaks[tid>>5]=peak;__syncthreads();
 if(!tid){float p=0;for(int w=0;w<8;++w)p=fmaxf(p,peaks[w]);scale=fmaxf(p/448.f,1.e-30f);scales[row]=scale;}
 __syncthreads();
 for(int c=tid;c<k;c+=256)codes[std::int64_t(row)*k+c]=__nv_fp8_e4m3(value(c)/scale).__x;
}
__device__ inline float row_fp8_dot(const unsigned char* w,const unsigned char* x,int k){
 float sum=0;for(int c=threadIdx.x&31;c<k;c+=32)sum=fmaf(row_fp8_value(w[c]),row_fp8_value(x[c]),sum);
 for(int d=16;d;d>>=1)sum+=__shfl_down_sync(0xffffffffu,sum,d);return sum;
}
}
