// SPDX-License-Identifier: Apache-2.0
template<int G> __global__ void hist_candidates(const bf* rot,const bf* ci,const float* peak,float* losses,signed char* codes,int T){
 __shared__ float ha[256];__shared__ int hc[256];int lane=threadIdx.x&15,lg=threadIdx.x/16,g=blockIdx.x*16+lg,t=blockIdx.y,d=blockIdx.z,dt=d*T+t;unsigned mask=0xffffu<<((threadIdx.x&16)?16:0);if(g>=NK/G)return;float z=__bfloat162float(rot[t*NK+g*G+lane%G])*__bfloat162float(ci[d*NK+g*G+lane%G]);
 #pragma unroll
 for(int a=0;a<5;a++){ha[threadIdx.x]=0;hc[threadIdx.x]=0;__syncwarp(mask);float sc=fmaxf(peak[dt]*((.5f+.125f*a)/119.f),1e-30f),v=z*__frcp_rn(sc);int q=max(-7,min(7,__float2int_rn((v+7)*.0625f)));float e=v-16*q+7;int tr=int(floorf(e+8))+1;
 if(lane<G&&q> -7&&tr>=1&&tr<=14){atomicAdd(ha+lg*16+tr,32*e+256);atomicAdd(hc+lg*16+tr,1);}
 float s1=lane<G?e:0,s2=lane<G?e*e:0;
 #pragma unroll
 for(int sh=1;sh<16;sh*=2){s1+=__shfl_xor_sync(mask,s1,sh,16);s2+=__shfl_xor_sync(mask,s2,sh,16);}
 __syncwarp(mask);float add=ha[threadIdx.x];int count=hc[threadIdx.x];
 #pragma unroll
 for(int sh=1;sh<16;sh*=2){float oa=__shfl_up_sync(mask,add,sh,16);int oc=__shfl_up_sync(mask,count,sh,16);if(lane>=sh){add+=oa;count+=oc;}}
 float loss=(s2+add)-2*lane*(s1+16*count)+G*lane*lane;if(lane==15)loss=INFINITY;int bc=lane-7;
 #pragma unroll
 for(int sh=8;sh;sh/=2){float ol=__shfl_down_sync(mask,loss,sh,16);int oc=__shfl_down_sync(mask,bc,sh,16);if(lane+sh<16&&(ol<loss||(ol==loss&&oc<bc))){loss=ol;bc=oc;}}
 if(!lane){losses[(dt*5+a)*(NK/G)+g]=fmaxf(0.f,loss)*sc*sc;codes[(dt*5+a)*(NK/G)+g]=bc;}
 __syncwarp(mask);}
}
