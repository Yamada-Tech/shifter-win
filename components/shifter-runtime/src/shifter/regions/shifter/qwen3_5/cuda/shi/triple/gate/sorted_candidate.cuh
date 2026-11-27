// SPDX-License-Identifier: Apache-2.0
template<int G> __global__ void sorted_candidates(const bf* rot,const bf* ci,const float* peak,float* losses,signed char* codes,int T){constexpr int W=2*G;int lane=threadIdx.x&(W-1),g=blockIdx.x*(256/W)+threadIdx.x/W,t=blockIdx.y,d=blockIdx.z,dt=d*T+t;if(g>=NK/G)return;float z=__bfloat162float(rot[dt*NK+g*G+lane%G])*__bfloat162float(ci[d*NK+g*G+lane%G]);
 #pragma unroll
 for(int a=0;a<5;a++){float sc=fmaxf(peak[dt]*((.5f+.125f*a)/119.f),1e-30f),v=z*__frcp_rn(sc);int q=max(-7,min(7,__float2int_rn((v+7)*.0625f)));float e=v-16*q+7;int transition=int(floorf(e+8))+1;bool event=lane<G&&q> -7&&transition>=1&&transition<=14;int key=(event?transition:15)*32+lane;float add=event?32*e+256:0;float s1=lane<G?e:0,s2=lane<G?e*e:0;if(lane==W-1)key=0;
 #pragma unroll
 for(int sh=1;sh<W;sh*=2){s1+=__shfl_xor_sync(0xffffffffu,s1,sh,W);s2+=__shfl_xor_sync(0xffffffffu,s2,sh,W);}
 #pragma unroll
 for(int size=2;size<=W;size*=2){
 #pragma unroll
 for(int stride=size/2;stride;stride/=2){int other=__shfl_xor_sync(0xffffffffu,key,stride,W);float oa=__shfl_xor_sync(0xffffffffu,add,stride,W);bool wantmin=((lane&size)==0)==((lane&stride)==0);if(wantmin?other<key:other>key){key=other;add=oa;}}}
 int count=key>0&&key<15*32;
 #pragma unroll
 for(int sh=1;sh<W;sh*=2){float oa=__shfl_up_sync(0xffffffffu,add,sh,W);int oc=__shfl_up_sync(0xffffffffu,count,sh,W);if(lane>=sh){add+=oa;count+=oc;}}
 int lo=key/32,next=__shfl_down_sync(0xffffffffu,key,1,W)/32,hi=lane==W-1?14:next-1;hi=min(14,hi);float center=(s1+16*count)/G;int delta=max(lo,min(hi,__float2int_rn(center)));float loss=(s2+add)-2*delta*(s1+16*count)+G*delta*delta;if(lo>hi||lo>14)loss=INFINITY;int bc=delta-7;
 #pragma unroll
 for(int sh=W/2;sh;sh/=2){float ol=__shfl_down_sync(0xffffffffu,loss,sh,W);int oc=__shfl_down_sync(0xffffffffu,bc,sh,W);if(lane+sh<W&&(ol<loss||(ol==loss&&oc<bc))){loss=ol;bc=oc;}}
 if(!lane){losses[(dt*5+a)*(NK/G)+g]=fmaxf(0.f,loss)*sc*sc;codes[(dt*5+a)*(NK/G)+g]=bc;}}
}
