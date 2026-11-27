// SPDX-License-Identifier: Apache-2.0
template<bool Maximum,int Threads> __device__ float cheap_reduce(float v,float* sh){int lane=threadIdx.x&31,warp=threadIdx.x/32;for(int s=16;s;s/=2){float o=__shfl_down_sync(0xffffffffu,v,s);v=Maximum?fmaxf(v,o):v+o;}if(!lane)sh[warp]=v;__syncthreads();if(!warp){v=lane<Threads/32?sh[lane]:0.f;for(int s=16;s;s/=2){float o=__shfl_down_sync(0xffffffffu,v,s);v=Maximum?fmaxf(v,o):v+o;}if(!lane)sh[0]=v;}__syncthreads();v=sh[0];__syncthreads();return v;}
template<int Threads> __device__ void cheap_sum5(float (&v)[5],float* sh){int lane=threadIdx.x&31,warp=threadIdx.x/32;
 #pragma unroll
 for(int a=0;a<5;a++){for(int shift=16;shift;shift/=2)v[a]+=__shfl_down_sync(0xffffffffu,v[a],shift);if(!lane)sh[a*(Threads/32)+warp]=v[a];}
 __syncthreads();if(!warp){
 #pragma unroll
 for(int a=0;a<5;a++){float value=lane<Threads/32?sh[a*(Threads/32)+lane]:0.f;for(int shift=16;shift;shift/=2)value+=__shfl_down_sync(0xffffffffu,value,shift);if(!lane)sh[a*(Threads/32)]=value;}}
 __syncthreads();
 #pragma unroll
 for(int a=0;a<5;a++)v[a]=sh[a*(Threads/32)];
 __syncthreads();}
template<int G,int Threads> __global__ void prepare_two_start_fused(const bf* rot,const bf* ci,unsigned char* packed,float* scales,float* dense,int T,int kc,int control){
 constexpr int V=NK/Threads;__shared__ float sh[5*Threads/32],sums[NK/G];__shared__ int cc[NK/G];int j=threadIdx.x,t=blockIdx.x,d=blockIdx.y,dt=d*T+t,kt=NK+2*kc;float z[V],peak=0,bs=0,best=INFINITY;
 #pragma unroll
 for(int i=0;i<V;i++){int k=j+i*Threads;z[i]=__bfloat162float(rot[t*NK+k])*__bfloat162float(ci[d*NK+k]);peak=fmaxf(peak,fabsf(z[i]));}
 peak=cheap_reduce<true,Threads>(peak,sh);
 // Ordinary A4 MSE chooses the main step first. Correction fit runs once.
 float costs[5]={},steps[5];
 #pragma unroll
 for(int a=0;a<5;a++){float step=fmaxf(__fdiv_rn(__fmul_rn(peak,(.5f+.125f*a)),7.f),1e-30f),invstep=__frcp_rn(step);steps[a]=step;
 #pragma unroll
 for(int i=0;i<V;i++){float q=fmaxf(-7.f,fminf(7.f,rintf(z[i]*invstep))),e=z[i]-q*step;costs[a]+=e*e;}}
 cheap_sum5<Threads>(costs,sh);
 #pragma unroll
 for(int a=0;a<5;a++)if(costs[a]<best){best=costs[a];bs=steps[a]*.0625f;}
 float inv=__frcp_rn(bs);
 #pragma unroll
 for(int i=0;i<V;i++){float v=__fdiv_rn(z[i],bs),be=INFINITY;int bq=0,bc=0;
 #pragma unroll
 for(int start=0;start<=7;start+=7){int q=max(-7,min(7,__float2int_rn((v-start)*.0625f)));float res=v-16*q;
 #pragma unroll
 for(int s=1;s<G;s*=2)res+=__shfl_xor_sync(0xffffffffu,res,s);
 int c=max(-7,min(7,__float2int_rn(res/G)));q=max(-7,min(7,__float2int_rn((v-c)*.0625f)));res=v-16*q;
 #pragma unroll
 for(int s=1;s<G;s*=2)res+=__shfl_xor_sync(0xffffffffu,res,s);
 c=max(-7,min(7,__float2int_rn(res/G)));float e=v-(16*q+c),loss=e*e;
 #pragma unroll
 for(int s=1;s<G;s*=2)loss+=__shfl_xor_sync(0xffffffffu,loss,s);
 if(loss<be){be=loss;bq=q;bc=c;}}
 if(control){bq=max(-7,min(7,__float2int_rn(v*.0625f)));bc=0;}
 int k=j+i*Threads,q=bq,neighbor=__shfl_xor_sync(0xffffffffu,q,1),sum=q;if(!(j&1))packed[std::int64_t(dt)*kt/2+k/2]=enc(q)|(enc(neighbor)<<4);if(dense)dense[std::int64_t(dt)*kt+k]=q;
 #pragma unroll
 for(int s=1;s<G;s*=2)sum+=__shfl_xor_sync(0xffffffffu,sum,s);
 if(!(j&(G-1))){sums[k/G]=sum*(16*bs);cc[k/G]=bc;}}
 __syncthreads();peak=0;for(int g=j;g<NK/G;g+=Threads)peak=fmaxf(peak,fabsf(sums[g]));peak=cheap_reduce<true,Threads>(peak,sh);float cs=0;best=INFINITY;
 #pragma unroll
 for(int a=0;a<5;a++){costs[a]=0;float sc=fmaxf(peak*((.5f+.125f*a)/7),1e-30f),inv=__frcp_rn(sc);steps[a]=sc;for(int g=j;g<NK/G;g+=Threads){float q=fmaxf(-7.f,fminf(7.f,rintf(sums[g]*inv))),e=sums[g]-q*sc;costs[a]+=e*e;}}
 cheap_sum5<Threads>(costs,sh);
 #pragma unroll
 for(int a=0;a<5;a++)if(costs[a]<best){best=costs[a];cs=steps[a];}
 float invcs=__frcp_rn(cs);for(int g=j;g<kc;g+=Threads){int q=g<NK/G?max(-7,min(7,__float2int_rn(sums[g]*invcs))):0,c=g<NK/G?cc[g]:0,nq=__shfl_xor_sync(0xffffffffu,q,1),nc=__shfl_xor_sync(0xffffffffu,c,1);if(!(g&1)){packed[std::int64_t(dt)*kt/2+(NK+g)/2]=enc(q)|(enc(nq)<<4);packed[std::int64_t(dt)*kt/2+(NK+kc+g)/2]=enc(c)|(enc(nc)<<4);}if(dense){dense[std::int64_t(dt)*kt+NK+g]=q;dense[std::int64_t(dt)*kt+NK+kc+g]=c;}}
 if(!j){scales[d*5*T+t]=256*bs;scales[d*5*T+T+t]=cs;scales[d*5*T+2*T+t]=bs;scales[d*5*T+3*T+t]=256*bs/cs;scales[d*5*T+4*T+t]=cs/bs;}
}
