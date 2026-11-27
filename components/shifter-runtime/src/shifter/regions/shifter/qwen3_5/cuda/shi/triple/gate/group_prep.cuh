// SPDX-License-Identifier: Apache-2.0
template<int N> __device__ float sum_const(const float* v){if constexpr(N==1)return v[0];else return sum_const<N/2>(v)+sum_const<N/2>(v+N/2);}
template<int G,int Threads> __global__ void prepare_group_owned(const bf* rot,const bf* ci,unsigned char* packed,float* scales,float* dense,int T,int kc,int control,bool separate,float gate_base,float gate_sum,float up_base,float up_sum){
 constexpr int V=(NK/G+Threads-1)/Threads;__shared__ float sh[5*Threads/32],sums[NK/G];__shared__ int cc[NK/G];int j=threadIdx.x,t=blockIdx.x,kt=NK+2*kc;float z[V][G],peak=0;int d=blockIdx.y;ci+=d*NK;if(separate)rot+=std::int64_t(d)*T*NK;
 const float base_clip=d?up_base:gate_base,sum_clip=d?up_sum:gate_sum;packed+=std::int64_t(d)*T*kt/2;scales+=d*5*T;if(dense)dense+=std::int64_t(d)*T*kt;
 #pragma unroll
 for(int i=0;i<V;i++){
  int g=i*Threads+j;
  #pragma unroll
  for(int h=0;h<G/8;h++){
   uint4 xx={0,0,0,0},ic={0,0,0,0};if(g<NK/G){xx=*reinterpret_cast<const uint4*>(rot+t*NK+g*G+h*8);ic=*reinterpret_cast<const uint4*>(ci+g*G+h*8);}
   unsigned xs[4]={xx.x,xx.y,xx.z,xx.w},cs[4]={ic.x,ic.y,ic.z,ic.w};
   #pragma unroll
   for(int k=0;k<4;k++){float2 a=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xs[k])),b=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cs[k]));z[i][h*8+k*2]=a.x*b.x;z[i][h*8+k*2+1]=a.y*b.y;peak=fmaxf(peak,fmaxf(fabsf(a.x*b.x),fabsf(a.y*b.y)));}
  }
 }
 peak=cheap_reduce<true,Threads>(peak,sh);float costs[5]={},steps[5];
 float base_step;
 if(base_clip>0.f)base_step=fmaxf(__fdiv_rn(__fmul_rn(peak,base_clip),7.f),1e-30f);
 else {
 #pragma unroll
 for(int a=0;a<5;a++){float step=fmaxf(__fdiv_rn(__fmul_rn(peak,.5f+.125f*a),7.f),1e-30f),inv=__frcp_rn(step);steps[a]=step;
 #pragma unroll
 for(int i=0;i<V;i++){
 #pragma unroll
 for(int k=0;k<G;k++){float q=fmaxf(-7.f,fminf(7.f,rintf(z[i][k]*inv))),e=z[i][k]-q*step;costs[a]+=e*e;}}}
 cheap_sum5<Threads>(costs,sh);int choice=0;for(int a=1;a<5;a++)if(costs[a]<costs[choice])choice=a;base_step=steps[choice];}
 float bs=base_step*.0625f,inv=__frcp_rn(bs);
 #pragma unroll
 for(int i=0;i<V;i++){
  int g=i*Threads+j;float v[G],res[G],best=INFINITY;unsigned chosen[G/8]={};int bc=0,bestSum=0;
  #pragma unroll
  for(int k=0;k<G;k++)v[k]=z[i][k]*inv;
  #pragma unroll
  for(int start=0;start<=7;start+=7){
   #pragma unroll
   for(int k=0;k<G;k++){float q=fmaxf(-7.f,fminf(7.f,rintf((v[k]-start)*.0625f)));res[k]=v[k]-16*q;}
   float c=fmaxf(-7.f,fminf(7.f,rintf(sum_const<G>(res)/G)));unsigned words[G/8]={};int sumq=0;
   #pragma unroll
   for(int k=0;k<G;k++){int q=max(-7,min(7,__float2int_rn((v[k]-c)*.0625f)));res[k]=v[k]-16*q;words[k/8]|=enc(q)<<(4*(k%8));sumq+=q;}
   c=fmaxf(-7.f,fminf(7.f,rintf(sum_const<G>(res)/G)));
   #pragma unroll
   for(int k=0;k<G;k++){float e=res[k]-c;res[k]=e*e;}
   float loss=sum_const<G>(res);if(loss<best){best=loss;bc=int(c);bestSum=sumq;
   #pragma unroll
   for(int h=0;h<G/8;h++)chosen[h]=words[h];}
  }
  if(control){bc=0;bestSum=0;for(int h=0;h<G/8;h++)chosen[h]=0;for(int h=0;h<G;h++){int q=max(-7,min(7,__float2int_rn(v[h]*.0625f)));chosen[h/8]|=enc(q)<<(4*(h%8));bestSum+=q;}}
  if(g<NK/G){
   #pragma unroll
   for(int h=0;h<G/8;h++){
    *reinterpret_cast<unsigned*>(packed+std::int64_t(t)*kt/2+g*G/2+h*4)=chosen[h];
    if(dense){
     #pragma unroll
     for(int k=0;k<8;k++)dense[std::int64_t(t)*kt+g*G+h*8+k]=dec((chosen[h]>>(4*k))&15);}
   }
   sums[g]=bestSum*(16*bs);cc[g]=bc;
  }
 }

 __syncthreads();peak=0;for(int g=j;g<NK/G;g+=Threads)peak=fmaxf(peak,fabsf(sums[g]));peak=cheap_reduce<true,Threads>(peak,sh);
 float cs;
 if(sum_clip>0.f)cs=fmaxf(peak*(sum_clip/7.f),1e-30f);
 else {
 #pragma unroll
 for(int a=0;a<5;a++){costs[a]=0;float step=fmaxf(peak*((.5f+.125f*a)/7),1e-30f),iv=__frcp_rn(step);steps[a]=step;for(int g=j;g<NK/G;g+=Threads){float q=fmaxf(-7.f,fminf(7.f,rintf(sums[g]*iv))),e=sums[g]-q*step;costs[a]+=e*e;}}
 cheap_sum5<Threads>(costs,sh);int choice=0;for(int a=1;a<5;a++)if(costs[a]<costs[choice])choice=a;cs=steps[choice];}
 float ic=__frcp_rn(cs);
 for(int g=j;g<kc;g+=Threads){int q=g<NK/G?max(-7,min(7,__float2int_rn(sums[g]*ic))):0,c=g<NK/G?cc[g]:0;int nq=__shfl_xor_sync(0xffffffffu,q,1),nc=__shfl_xor_sync(0xffffffffu,c,1);if(!(g&1)){packed[std::int64_t(t)*kt/2+(NK+g)/2]=enc(q)|(enc(nq)<<4);packed[std::int64_t(t)*kt/2+(NK+kc+g)/2]=enc(c)|(enc(nc)<<4);}if(dense){dense[std::int64_t(t)*kt+NK+g]=q;dense[std::int64_t(t)*kt+NK+kc+g]=c;}}
 if(!j){scales[t]=256*bs;scales[T+t]=cs;scales[2*T+t]=bs;scales[3*T+t]=256*bs/cs;scales[4*T+t]=cs/bs;}
}
