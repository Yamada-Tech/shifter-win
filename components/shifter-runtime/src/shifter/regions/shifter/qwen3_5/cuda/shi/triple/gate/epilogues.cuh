// SPDX-License-Identifier: Apache-2.0
struct DoubleFloatOutput {float* data;int rows;};
struct RawFinish {

 template<class S> static constexpr int kSharedBytes=0;
 template<class S,bool Full,class Output> __device__ void finish_tile(Output output,unsigned char*,float(&v)[S::kMmaTokens][S::kMmaRows][4],int rb,int tb,int,int tokens)const{
  const int tid=threadIdx.x-S::kProducerThreads,warp=tid/32,lane=tid&31;
#pragma unroll
  for(int mt=0;mt<S::kMmaTokens;++mt)
#pragma unroll
  for(int mr=0;mr<S::kMmaRows;++mr)
#pragma unroll
  for(int j=0;j<4;j+=2){
   const int t=tb+(warp/S::kWarpsRows)*S::kWarpTokens+mt*16+(lane>>2)+(j>=2?8:0);
   const int r=rb+(warp%S::kWarpsRows)*S::kWarpRows+mr*8+2*(lane&3);
   if(t<tokens){
    const auto idx=std::int64_t(t)*output.rows+r;
 const float a=v[mt][mr][j],b=v[mt][mr][j+1];
    *reinterpret_cast<float2*>(output.data+std::int64_t(t)*output.rows+r)=make_float2(a,b);
   }
  }
 }
};
struct DoubleFloatFinish {
 const float* partial;
 template<class S> static constexpr int kSharedBytes=0;
 template<class S,bool Full,class Output> __device__ void finish_tile(Output output,unsigned char*,float(&v)[S::kMmaTokens][S::kMmaRows][4],int rb,int tb,int,int tokens)const{
  const int tid=threadIdx.x-S::kProducerThreads,warp=tid/32,lane=tid&31;
#pragma unroll
  for(int mt=0;mt<S::kMmaTokens;++mt)
#pragma unroll
  for(int mr=0;mr<S::kMmaRows;++mr)
#pragma unroll
  for(int j=0;j<4;j+=2){
   const int t=tb+(warp/S::kWarpsRows)*S::kWarpTokens+mt*16+(lane>>2)+(j>=2?8:0);
   const int r=rb+(warp%S::kWarpsRows)*S::kWarpRows+mr*8+2*(lane&3);
   if(t<tokens){
    const auto idx=std::int64_t(t)*output.rows+r;
 const float a=v[mt][mr][j]+(partial?partial[idx]:0.f),b=v[mt][mr][j+1]+(partial?partial[idx+1]:0.f);
    *reinterpret_cast<float2*>(output.data+std::int64_t(t)*output.rows+r)=make_float2(a/(1.f+expf(-a)),b/(1.f+expf(-b)));
   }
  }
 }
};
struct DoubleOutputFinish {
 const float* gate;
 __nv_bfloat16* output;
 int rows,mode;
 const float* partial;
 template<class S> static constexpr int kSharedBytes=0;
 template<class S,bool Full,class Output> __device__ void finish_tile(Output,unsigned char*,float(&v)[S::kMmaTokens][S::kMmaRows][4],int rb,int tb,int,int tokens)const{
  const int tid=threadIdx.x-S::kProducerThreads,warp=tid/32,lane=tid&31;
#pragma unroll
  for(int mt=0;mt<S::kMmaTokens;++mt)
#pragma unroll
  for(int mr=0;mr<S::kMmaRows;++mr)
#pragma unroll
  for(int j=0;j<4;j+=2){
   const int t=tb+(warp/S::kWarpsRows)*S::kWarpTokens+mt*16+(lane>>2)+(j>=2?8:0);
   const int r=rb+(warp%S::kWarpsRows)*S::kWarpRows+mr*8+2*(lane&3);
   if(t<tokens){
    const auto i=std::int64_t(t)*rows+r;
    float a=v[mt][mr][j]+(partial?partial[i]:0.f),b=v[mt][mr][j+1]+(partial?partial[i+1]:0.f);
    if(mode==2){const float2 g=*reinterpret_cast<const float2*>(gate+i);a=g.x*a;b=g.y*b;}
    else if(mode==1){const float2 z=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(output+i));a+=z.x;b+=z.y;}
    *reinterpret_cast<__nv_bfloat162*>(output+i)=__floats2bfloat162_rn(a,b);
   }
  }
 }
};
