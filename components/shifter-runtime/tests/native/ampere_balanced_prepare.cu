// SPDX-License-Identifier: Apache-2.0
// Small C ABI harness for the production balanced-H512 activation preparation.
#define SHIFTER_BALANCED_PREPARE_DEBUG 1
#include "shifter/kernels/cuda/linear/pquant/balanced_a8.cuh"
#include <vector>
using namespace shifter_native::ops::detail;
extern "C" int balanced_prepare_debug(const unsigned short* input,const unsigned short* signs,const unsigned short* ci_pre,int t,int k,int domains,signed char* codes,float* scales,float* debug){
 void *dx=nullptr,*ds=nullptr,*dp=nullptr; signed char* dq=nullptr;float* da=nullptr;float* dd=nullptr;
 auto cleanup=[&]{cudaFree(dx);cudaFree(ds);cudaFree(dp);cudaFree(dq);cudaFree(da);cudaFree(dd);};
 #define TRY(call) do{auto e=(call);if(e!=cudaSuccess){cleanup();return int(e);}}while(0)
 TRY(cudaMalloc(&dx,size_t(t)*k*2));TRY(cudaMalloc(&ds,k*2));TRY(cudaMalloc(&dp,size_t(domains)*k*4));TRY(cudaMalloc(&dq,size_t(domains)*t*k));TRY(cudaMalloc(&da,size_t(domains)*t*4));
 if(debug)TRY(cudaMalloc(&dd,size_t(domains)*t*k*3*4));
 TRY(cudaMemcpy(dx,input,size_t(t)*k*2,cudaMemcpyHostToDevice));TRY(cudaMemcpy(ds,signs,k*2,cudaMemcpyHostToDevice));TRY(cudaMemcpy(dp,ci_pre,size_t(domains)*k*4,cudaMemcpyHostToDevice));
 PquantOperands p{};p.x=(const __nv_bfloat16*)dx;p.tokens=t;p.k=k;p.rows=domains==2?34816:5120;
 PquantA8Workspace a{};a.codes=dq;a.scales=da;auto d=pquant_domains(p.rows);
 auto launch=[&]<int K>(){quantize_balanced_h512_a8<K><<<dim3(t,domains),256>>>(p,a,d,(const __nv_bfloat16*)ds,(const __nv_bfloat16*)dp+k,p.rows/domains,dd);};
 if(k==5120)launch.template operator()<5120>();else if(k==6144)launch.template operator()<6144>();else if(k==17408)launch.template operator()<17408>();else{cleanup();return -1;}
 TRY(cudaDeviceSynchronize());TRY(cudaMemcpy(codes,dq,size_t(domains)*t*k,cudaMemcpyDeviceToHost));TRY(cudaMemcpy(scales,da,size_t(domains)*t*4,cudaMemcpyDeviceToHost));if(debug)TRY(cudaMemcpy(debug,dd,size_t(domains)*t*k*3*4,cudaMemcpyDeviceToHost));cleanup();return 0;
}

extern "C" int balanced_prepare(const unsigned short* input,const unsigned short* signs,const unsigned short* ci_pre,int t,int k,int domains,signed char* codes,float* scales){return balanced_prepare_debug(input,signs,ci_pre,t,k,domains,codes,scales,nullptr);}
