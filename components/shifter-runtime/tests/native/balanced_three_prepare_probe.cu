// Test-only preparation readback; uses the production numerical preparation.
#include "shifter/kernels/cuda/linear/pquant/balanced_three_prepare.cuh"
#include <cstdint>
using namespace shifter_native::ops::detail::balanced_three;
extern "C" int balanced_prepare_probe(const void* x,const void* ci,const void* pre,const void* signs,int k,int t,void* codes,void* scales){
 void *dx=nullptr,*dc=nullptr,*dp=nullptr,*ds=nullptr,*da=nullptr,*dscale=nullptr;int kc=(k/8+255)/256*256,kt=k+2*kc;cudaError_t error=cudaSuccess;
 #define CHECK(call) if((error=(call))!=cudaSuccess)goto cleanup
 CHECK(cudaMalloc(&dx,size_t(k)*t*2));CHECK(cudaMalloc(&dc,k*2));CHECK(cudaMalloc(&dp,k*2));CHECK(cudaMalloc(&ds,k*2));CHECK(cudaMalloc(&da,size_t(kt)*t/2));CHECK(cudaMalloc(&dscale,t*3*4));
 CHECK(cudaMemcpy(dx,x,size_t(k)*t*2,cudaMemcpyHostToDevice));CHECK(cudaMemcpy(dc,ci,k*2,cudaMemcpyHostToDevice));CHECK(cudaMemcpy(dp,pre,k*2,cudaMemcpyHostToDevice));CHECK(cudaMemcpy(ds,signs,k*2,cudaMemcpyHostToDevice));
 #define LAUNCH(K) constexpr int shared=preparation_shared_bytes<K>; CHECK(cudaFuncSetAttribute(prepare<K,true,false>,cudaFuncAttributeMaxDynamicSharedMemorySize,shared));prepare<K,true,false><<<t,512,shared>>>((const bf*)dx,(const bf*)dc,(unsigned char*)da,(float*)dscale,t,kc,(const bf*)ds,(const bf*)dp)
 switch(k){case 5120:{LAUNCH(5120);break;}case 6144:{LAUNCH(6144);break;}case 17408:{LAUNCH(17408);break;}default:error=cudaErrorInvalidValue;goto cleanup;}
 CHECK(cudaGetLastError());CHECK(cudaDeviceSynchronize());CHECK(cudaMemcpy(codes,da,size_t(kt)*t/2,cudaMemcpyDeviceToHost));CHECK(cudaMemcpy(scales,dscale,t*3*4,cudaMemcpyDeviceToHost));
 cleanup:cudaFree(dx);cudaFree(dc);cudaFree(dp);cudaFree(ds);cudaFree(da);cudaFree(dscale);return int(error);
}
