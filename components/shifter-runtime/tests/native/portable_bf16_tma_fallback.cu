// Compile with HAS_TMA=0. This invokes the production TMA wrapper and its portable dispatch.
#include "shifter/kernels/cuda/linear/kernels/bf16/bf16_template_launch.cuh"
#include "shifter/kernels/cuda/linear/kernels/bf16/bf16_schedule.cuh"
#include <vector>
#include <cstdio>
#include <stdexcept>
#include <cmath>
namespace shifter_native {
void cuda_check(cudaError_t e,const char* expression,const char*,int){if(e!=cudaSuccess)throw std::runtime_error(std::string(expression)+": "+cudaGetErrorString(e));}
}
using namespace shifter_native::ops;
using namespace shifter_native::ops::detail;
using Tma = Bf16A16TmaMmaSchedule<64,32,64,16,16,3>;
struct PartitionOutput {
 float* data;int rows,tokens;
 __device__ void store(int row,int token,float value)const {data[(blockIdx.z*tokens+token)*rows+row]=value;}
};
float xvalue(int token,int col){return float((token*7+col*3)%17-8)/16;}
float wvalue(int row,int col){return float((row*11+col*5)%19-9)/16;}
template<class Schedule,class Epilogue>
void test_output(int n,int k,int t,const char* name,Epilogue ep){
 std::vector<__nv_bfloat16>x(t*k),w(n*k),result(n*t);
 for(int token=0;token<t;++token)for(int c=0;c<k;++c)x[token*k+c]=__float2bfloat16(xvalue(token,c));
 for(int row=0;row<n;++row)for(int c=0;c<k;++c)w[row*k+c]=__float2bfloat16(wvalue(row,c));
 __nv_bfloat16 *dx,*dw,*dy;
 CUDA_CHECK(cudaMalloc(&dx,x.size()*2));CUDA_CHECK(cudaMalloc(&dw,w.size()*2));CUDA_CHECK(cudaMalloc(&dy,(result.size()+64)*2));
 CUDA_CHECK(cudaMemcpy(dx,x.data(),x.size()*2,cudaMemcpyHostToDevice));CUDA_CHECK(cudaMemcpy(dw,w.data(),w.size()*2,cudaMemcpyHostToDevice));CUDA_CHECK(cudaMemset(dy,0x55,(result.size()+64)*2));
 launch_bf16_a16_tma_mma<Schedule,1>(Bf16A16Operands{dx,dw,n,k,t},LinearBf16Output{dy,n},ep,nullptr);
 CUDA_CHECK(cudaDeviceSynchronize());CUDA_CHECK(cudaMemcpy(result.data(),dy,result.size()*2,cudaMemcpyDeviceToHost));
 for(int token=0;token<t;++token)for(int row=0;row<n;++row){int numerator=0;for(int c=0;c<k;++c)numerator+=int(xvalue(token,c)*16)*int(wvalue(row,c)*16);float expected=__bfloat162float(__float2bfloat16(float(numerator)/256));if(__bfloat162float(result[token*n+row])!=expected)throw std::runtime_error(std::string(name)+" output mismatch");}
 unsigned short guard[64];CUDA_CHECK(cudaMemcpy(guard,dy+result.size(),sizeof guard,cudaMemcpyDeviceToHost));for(auto v:guard)if(v!=0x5555)throw std::runtime_error("output tail overwrite");
 CUDA_CHECK(cudaFree(dx));CUDA_CHECK(cudaFree(dw));CUDA_CHECK(cudaFree(dy));printf("%s N%d K%d T%d: exact BF16 oracle and tail canary passed\n",name,n,k,t);
}
void test_split(){
 constexpr int n=80,k=264,t=19,splits=3,part=k/splits;
 std::vector<__nv_bfloat16>x(t*k),w(n*k);std::vector<float>result(splits*t*n);
 for(int token=0;token<t;++token)for(int c=0;c<k;++c)x[token*k+c]=__float2bfloat16(xvalue(token,c));
 for(int row=0;row<n;++row)for(int c=0;c<k;++c)w[row*k+c]=__float2bfloat16(wvalue(row,c));
 __nv_bfloat16 *dx,*dw;float*dy;CUDA_CHECK(cudaMalloc(&dx,x.size()*2));CUDA_CHECK(cudaMalloc(&dw,w.size()*2));CUDA_CHECK(cudaMalloc(&dy,result.size()*4));CUDA_CHECK(cudaMemcpy(dx,x.data(),x.size()*2,cudaMemcpyHostToDevice));CUDA_CHECK(cudaMemcpy(dw,w.data(),w.size()*2,cudaMemcpyHostToDevice));
 launch_bf16_a16_tma_mma<Bf16RowTailSchedule<Tma>,splits>(Bf16A16Operands{dx,dw,n,k,t},PartitionOutput{dy,n,t},LinearIdentityEpilogue{},nullptr);
 CUDA_CHECK(cudaDeviceSynchronize());CUDA_CHECK(cudaMemcpy(result.data(),dy,result.size()*4,cudaMemcpyDeviceToHost));
 for(int token=0;token<t;++token)for(int row=0;row<n;++row){int total=0;float sum=0;for(int split=0;split<splits;++split){int numerator=0;for(int c=split*part;c<(split+1)*part;++c)numerator+=int(xvalue(token,c)*16)*int(wvalue(row,c)*16);float actual=result[(split*t+token)*n+row];if(actual!=float(numerator)/256)throw std::runtime_error("split-K partial mismatch");total+=numerator;sum+=actual;}if(sum!=float(total)/256)throw std::runtime_error("split-K reconstruction mismatch");}
 CUDA_CHECK(cudaFree(dx));CUDA_CHECK(cudaFree(dw));CUDA_CHECK(cudaFree(dy));puts("Split-K identity N80 K264 T19 splits3 (K88 per split): exact FP32 partials and reconstruction passed");
}
int main(){try{test_output<Tma>(1152,2560,19,"Warp-store epilogue",Bf16MmaWarpStoreEpilogue{});test_output<Tma>(1152,2560,19,"TMA-vector portable mapping",Bf16TmaVectorEpilogue{});test_output<Bf16RowTailSchedule<Tma>>(1153,264,19,"Row-tail TMA-vector portable mapping",Bf16TmaRowVectorEpilogue{});test_split();}catch(const std::exception&e){fprintf(stderr,"%s\n",e.what());return 1;}}
