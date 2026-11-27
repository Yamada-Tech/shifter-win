// nvcc -std=c++20 -arch=sm_86 -I src tests/native/portable_fp8_mma.cu -o /tmp/portable_fp8_mma
#include "shifter/kernels/cuda/linear/kernels/fp8/fp8_a8_mma.cuh"
#include <vector>
#include <cmath>
#include <cstdio>
using namespace shifter_native::ops;
using namespace shifter_native::ops::detail;
using S = Fp8A8MmaSchedule<32,32,64,2,2,2,1,Cache::cg,Cache::cg,Fp8MmaFragmentPipeline::PingPong,Fp8MmaRaster::TokenFast>;
__global__ void probe(const unsigned char* a,const unsigned char* b,float* result){
 __shared__ unsigned char sa[32*64],sb[32*64];
 for(int i=threadIdx.x;i<32*64;i+=blockDim.x){int row=i/64,col=i%64;int addr=row*64+fp8_mma_shared_byte<S>(row,col);sa[addr]=a[i];sb[addr]=b[i];}
 __syncthreads();float accum[S::kMmaTokens][S::kMmaRows][4]={};int warp=threadIdx.x/32,lane=threadIdx.x%32;
 fp8_mma_compute_stage<S>(sa,sb,accum,warp,lane);
 for(int mt=0;mt<S::kMmaTokens;++mt)for(int mr=0;mr<S::kMmaRows;++mr){int token=warp/S::kWarpsRows*S::kWarpTokens+mt*16+lane/4;int row=warp%S::kWarpsRows*S::kWarpRows+mr*8+(lane%4)*2;result[token*32+row]=accum[mt][mr][0];result[token*32+row+1]=accum[mt][mr][1];result[(token+8)*32+row]=accum[mt][mr][2];result[(token+8)*32+row+1]=accum[mt][mr][3];}
}
float decode(unsigned v){unsigned e=(v>>3)&15,m=v&7;return (v&128?-1.f:1.f)*(e?std::ldexp(1.f+m/8.f,int(e)-7):std::ldexp(float(m),-9));}
#define CHECK(x) do{auto status=(x);if(status!=cudaSuccess){fprintf(stderr,"%s\n",cudaGetErrorString(status));return 1;}}while(0)
int full_kernel();
int main(){std::vector<unsigned char>a(32*64),b(a.size());std::vector<float>out(32*32);for(int i=0;i<int(a.size());++i){a[i]=(i*37+19)%256;b[i]=(i*73+7)%256;if((a[i]&127)==127)a[i]=0;if((b[i]&127)==127)b[i]=0;}unsigned char *da,*db;float*dc;CHECK(cudaMalloc(&da,a.size()));CHECK(cudaMalloc(&db,b.size()));CHECK(cudaMalloc(&dc,out.size()*4));CHECK(cudaMemcpy(da,a.data(),a.size(),cudaMemcpyHostToDevice));CHECK(cudaMemcpy(db,b.data(),b.size(),cudaMemcpyHostToDevice));probe<<<1,128>>>(da,db,dc);CHECK(cudaDeviceSynchronize());CHECK(cudaMemcpy(out.data(),dc,out.size()*4,cudaMemcpyDeviceToHost));float worst=0;for(int t=0;t<32;++t)for(int r=0;r<32;++r){double sum=0;for(int k=0;k<64;++k)sum+=double(decode(a[t*64+k]))*decode(b[r*64+k]);float diff=std::abs(out[t*32+r]-float(sum));worst=std::max(worst,diff);if(diff>std::max(.01f,std::abs(float(sum))*1e-6f)){fprintf(stderr,"mismatch t%d r%d: %.9g != %.9g\n",t,r,out[t*32+r],float(sum));return 2;}}printf("Materialized FP8 operands through portable BF16 MMA: 1024 independent decoded dot products pass; maximum absolute FP32 reduction difference %.9g\n",worst);return full_kernel();}

int full_kernel(){
 constexpr int t=19,n=32,k=128;
 std::vector<unsigned char>a(t*k),b(n*k);std::vector<float>xs(t);std::vector<__nv_bfloat16>ws(n),out(t*n);
 for(int i=0;i<t*k;++i)a[i]=((i*37)%64+16)|((i%3)?128:0);
 for(int i=0;i<n*k;++i)b[i]=((i*19)%64+16)|((i%5)?0:128);
 for(int i=0;i<t;++i)xs[i]=float(i%4+1)/16;
 for(int i=0;i<n;++i)ws[i]=__float2bfloat16(float(i%3+1)/8);
 unsigned char *da,*db;float*ds;__nv_bfloat16 *dw,*dy;
 CHECK(cudaMalloc(&da,a.size()));CHECK(cudaMalloc(&db,b.size()));CHECK(cudaMalloc(&ds,t*4));CHECK(cudaMalloc(&dw,n*2));CHECK(cudaMalloc(&dy,t*n*2));
 CHECK(cudaMemcpy(da,a.data(),a.size(),cudaMemcpyHostToDevice));CHECK(cudaMemcpy(db,b.data(),b.size(),cudaMemcpyHostToDevice));CHECK(cudaMemcpy(ds,xs.data(),t*4,cudaMemcpyHostToDevice));CHECK(cudaMemcpy(dw,ws.data(),n*2,cudaMemcpyHostToDevice));
 Fp8A8Operands operands{da,ds,db,dw,n,k,t};LinearBf16Output output{dy,n};
 fp8_a8_mma_kernel<S,false,LinearIdentityEpilogue,LinearBf16Output,Fp8IdentityRows><<<1,128,S::kSharedBytes>>>(operands,output,{}, {},0,t);
 CHECK(cudaDeviceSynchronize());CHECK(cudaMemcpy(out.data(),dy,t*n*2,cudaMemcpyDeviceToHost));
 for(int token=0;token<t;++token)for(int row=0;row<n;++row){float sum=0;for(int col=0;col<k;++col)sum+=decode(a[token*k+col])*decode(b[row*k+col]);float expected=__bfloat162float(__float2bfloat16(sum*xs[token]*__bfloat162float(ws[row])));if(__bfloat162float(out[token*n+row])!=expected){fprintf(stderr,"full kernel mismatch t%d r%d %.9g != %.9g\n",token,row,__bfloat162float(out[token*n+row]),expected);return 3;}}
 puts("Portable FP8 A8 production kernel: token tail T19, two K stages, activation and weight scales, BF16 epilogue all exact");return 0;
}
