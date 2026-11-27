#include "shifter/kernels/cuda/reduction/logprobs_common.cuh"
#include "shifter/kernels/cuda/common/cuda/memory.cuh"
#include <cuda_bf16.h>
#include <vector>
#include <cmath>
#include <cstdio>
#include <algorithm>
using namespace shifter_native::ops;
__global__ void unrelated(float* out) { auto* p=common::shared_storage<49152>(); p[threadIdx.x]=threadIdx.x; __syncthreads(); if(threadIdx.x==0) *out=p[31]; }
__global__ void probe(const __nv_bfloat16* x,float* out,int n) {
 float m=-INFINITY; for(int i=threadIdx.x;i<n;i+=256) m=fmaxf(m,__bfloat162float(x[i]));
 m=detail::logprob_block_max<256>(m); float s=0;
 for(int i=threadIdx.x;i<n;i+=256) s+=expf(__bfloat162float(x[i])-m);
 __shared__ float scratch[8]; s=common::block_reduce_sum<256>(s,scratch);
 if(threadIdx.x==0) *out=__bfloat162float(x[n-1])-m-logf(s);
}
#define CHECK(x) do {auto e=(x);if(e!=cudaSuccess){printf("CUDA: %s\n",cudaGetErrorString(e));return 1;}}while(0)
int main(){
 cudaFuncAttributes a{};CHECK(cudaFuncGetAttributes(&a,probe));printf("probe static shared bytes: %zu\n",a.sharedSizeBytes);if(a.sharedSizeBytes>128)return 2;
 for(int n:{513,248077}) {
  std::vector<__nv_bfloat16> x(n);double m=-INFINITY,s=0;
  for(int i=0;i<n;i++){x[i]=__float2bfloat16(float((i*37)%301-150)/16);m=std::max(m,double(__bfloat162float(x[i])));}
  for(auto v:x)s+=std::exp(double(__bfloat162float(v))-m);
  double expected=__bfloat162float(x.back())-m-std::log(s);__nv_bfloat16* d;float *o,actual;
  CHECK(cudaMalloc(&d,n*sizeof(*d)));CHECK(cudaMalloc(&o,sizeof(float)));CHECK(cudaMemcpy(d,x.data(),n*sizeof(*d),cudaMemcpyHostToDevice));
  unrelated<<<1,256>>>(o);probe<<<1,256>>>(d,o,n);CHECK(cudaGetLastError());CHECK(cudaMemcpy(&actual,o,sizeof(float),cudaMemcpyDeviceToHost));
  printf("rows=%d error=%.9g\n",n,std::abs(actual-expected));if(std::abs(actual-expected)>1e-5)return 3;CHECK(cudaFree(d));CHECK(cudaFree(o));
 }
 puts("PASS");
}
