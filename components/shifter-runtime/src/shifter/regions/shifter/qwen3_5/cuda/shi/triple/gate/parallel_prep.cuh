// SPDX-License-Identifier: Apache-2.0
__global__ void token_peak(const bf* rot,const bf* ci,float* peak,int T){__shared__ float sh[16];int j=threadIdx.x,t=blockIdx.x,d=blockIdx.y;float v=0;for(int k=j;k<NK;k+=512)v=fmaxf(v,fabsf(__bfloat162float(rot[t*NK+k])*__bfloat162float(ci[d*NK+k])));v=reduce<true>(v,sh);if(!j)peak[d*T+t]=v;}
// Two starts (0,+7), initial mean correction, one q update, then one final mean update.
// Store both means: the final main q is rounded using c_before, NOT c_after.
template<int G> __global__ void group_candidates(const bf* rot,const bf* ci,const float* peak,float* losses,signed char* codes,int T){
 constexpr int W=2*G;int lane=threadIdx.x&(W-1),g=blockIdx.x*(blockDim.x/W)+threadIdx.x/W,t=blockIdx.y,d=blockIdx.z,dt=d*T+t;if(g>=NK/G)return;
 float z=__bfloat162float(rot[t*NK+g*G+lane%G])*__bfloat162float(ci[d*NK+g*G+lane%G]);
 #pragma unroll
 for(int a=0;a<5;a++){float sc=fmaxf(peak[dt]*((.5f+.125f*a)/119.f),1e-30f),v=z*__frcp_rn(sc);int start=lane<G?0:7;
 int q0=max(-7,min(7,__float2int_rn((v-start)*.0625f)));float residual=v-16*q0;
 #pragma unroll
 for(int shift=1;shift<G;shift*=2)residual+=__shfl_xor_sync(0xffffffffu,residual,shift,W);
 int c0=max(-7,min(7,__float2int_rn(residual/G)));
 int q1=max(-7,min(7,__float2int_rn((v-c0)*.0625f)));residual=v-16*q1;
 #pragma unroll
 for(int shift=1;shift<G;shift*=2)residual+=__shfl_xor_sync(0xffffffffu,residual,shift,W);
 int c1=max(-7,min(7,__float2int_rn(residual/G)));float e=v-(16*q1+c1),loss=e*e;
 #pragma unroll
 for(int shift=1;shift<G;shift*=2)loss+=__shfl_xor_sync(0xffffffffu,loss,shift,W);
 float other=__shfl_xor_sync(0xffffffffu,loss,G,W);int other0=__shfl_xor_sync(0xffffffffu,c0,G,W),other1=__shfl_xor_sync(0xffffffffu,c1,G,W);
 if(!lane){if(other<loss){loss=other;c0=other0;c1=other1;}losses[(dt*5+a)*(NK/G)+g]=loss*sc*sc;codes[(dt*5+a)*(NK/G)+g]=(c1&15)|((c0&15)<<4);}}
}
template<int G> __global__ void prepare_finish(const bf* rot,const bf* ci,const float* peak,const float* losses,const signed char* codes,unsigned char* packed,float* scales,float* dense,int T,int kc){
 __shared__ float sh[16],sums[NK/G];__shared__ int cc[NK/G];int j=threadIdx.x,t=blockIdx.x,d=blockIdx.y,dt=d*T+t,kt=NK+2*kc;float best=INFINITY;int ba=0;
 #pragma unroll
 for(int a=0;a<5;a++){float loss=0;for(int g=j;g<NK/G;g+=512)loss+=losses[(dt*5+a)*(NK/G)+g];loss=reduce<false>(loss,sh);if(loss<best){best=loss;ba=a;}}
 float bs=fmaxf(peak[dt]*((.5f+.125f*ba)/119.f),1e-30f),invbs=__frcp_rn(bs);
 #pragma unroll
 for(int i=0;i<10;i++){int k=j+i*512,g=k/G;unsigned pair=(unsigned char)codes[(dt*5+ba)*(NK/G)+g];int c=int((pair&15)^8)-8,c_before=int((pair>>4)^8)-8;float v=__bfloat162float(rot[t*NK+k])*__bfloat162float(ci[d*NK+k])*invbs;int q=max(-7,min(7,__float2int_rn((v-c_before)*.0625f))),neighbor=__shfl_xor_sync(0xffffffffu,q,1),sum=q;if(!(j&1))packed[std::int64_t(dt)*kt/2+k/2]=enc(q)|(enc(neighbor)<<4);if(dense)dense[std::int64_t(dt)*kt+k]=q;
 #pragma unroll
 for(int s=1;s<G;s*=2)sum+=__shfl_xor_sync(0xffffffffu,sum,s);
 if(!(j&(G-1))){sums[g]=sum*(16*bs);cc[g]=c;}}
 __syncthreads();float pk=0;for(int g=j;g<NK/G;g+=512)pk=fmaxf(pk,fabsf(sums[g]));pk=reduce<true>(pk,sh);float cs=0;best=INFINITY;
 #pragma unroll
 for(int a=0;a<5;a++){float sc=fmaxf(pk*((.5f+.125f*a)/7),1e-30f),loss=0;float invsc=__frcp_rn(sc);for(int g=j;g<NK/G;g+=512){float q=fmaxf(-7.f,fminf(7.f,rintf(sums[g]*invsc)));float e=sums[g]-q*sc;loss+=e*e;}loss=reduce<false>(loss,sh);if(loss<best){best=loss;cs=sc;}}
 float invcs=__frcp_rn(cs);for(int g=j;g<kc;g+=512){int q=g<NK/G?max(-7,min(7,__float2int_rn(sums[g]*invcs))):0,c=g<NK/G?cc[g]:0;int nq=__shfl_xor_sync(0xffffffffu,q,1),nc=__shfl_xor_sync(0xffffffffu,c,1);if(!(g&1)){packed[std::int64_t(dt)*kt/2+(NK+g)/2]=enc(q)|(enc(nq)<<4);packed[std::int64_t(dt)*kt/2+(NK+kc+g)/2]=enc(c)|(enc(nc)<<4);}if(dense){dense[std::int64_t(dt)*kt+NK+g]=q;dense[std::int64_t(dt)*kt+NK+kc+g]=c;}}
 if(!j){scales[d*5*T+t]=256*bs;scales[d*5*T+T+t]=cs;scales[d*5*T+2*T+t]=bs;scales[d*5*T+3*T+t]=256*bs/cs;scales[d*5*T+4*T+t]=cs/bs;}
}
