// SPDX-License-Identifier: Apache-2.0
template<int G> __device__ float local_sum(float (&v)[G]){
 #pragma unroll
 for(int step=1;step<G;step*=2){
 #pragma unroll
 for(int j=0;j<G;j+=2*step)v[j]+=v[j+step];}
 return v[0];
}
template<int G,int Threads> __global__ void group_prepare(const bf* rot,const bf* ci,unsigned char* packed,float* scales,float* dense,int T,int kc,const bf* signs,int control,float base_clip,float sum_clip){
 constexpr int V=((NK/16+Threads-1)/Threads)*(16/G);__shared__ float sh[5*Threads/32],sums[NK/G];__shared__ int cc[NK/G];int j=threadIdx.x,t=blockIdx.x,kt=NK+2*kc;float z[V][G],peak=0;
 #pragma unroll
 for(int h=0;h<V/(16/G);h++){
  float v[16];int tile=h*Threads+j;
  #pragma unroll
  for(int pack=0;pack<2;pack++){
   uint4 xx={0,0,0,0},sg={0,0,0,0};if(tile<NK/16){xx=*reinterpret_cast<const uint4*>(rot+t*NK+tile*16+pack*8);sg=*reinterpret_cast<const uint4*>(signs+tile*16+pack*8);}
   unsigned bits[4]={xx.x^(sg.x&0x80008000u),xx.y^(sg.y&0x80008000u),xx.z^(sg.z&0x80008000u),xx.w^(sg.w&0x80008000u)};
   #pragma unroll
   for(int k=0;k<4;k++){float2 a=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bits[k]));v[pack*8+k*2]=a.x;v[pack*8+k*2+1]=a.y;}
  }
  #pragma unroll
  for(int step=1;step<16;step*=2){
   #pragma unroll
   for(int k=0;k<16;k++)if(!(k&step)){float a=v[k],b=v[k+step];v[k]=a+b;v[k+step]=a-b;}}
  #pragma unroll
  for(int step=1;step<32;step*=2){
   #pragma unroll
   for(int k=0;k<16;k++){float a=v[k],b=__shfl_xor_sync(0xffffffffu,a,step);v[k]=(j&step)?b-a:a+b;}}
  #pragma unroll
  for(int pack=0;pack<2;pack++){
   uint4 ic={0,0,0,0};if(tile<NK/16)ic=*reinterpret_cast<const uint4*>(ci+tile*16+pack*8);unsigned bits[4]={ic.x,ic.y,ic.z,ic.w};
   #pragma unroll
   for(int k=0;k<4;k++){
    float2 a=__bfloat1622float2(__floats2bfloat162_rn(v[pack*8+k*2]*.04419417382415922f,v[pack*8+k*2+1]*.04419417382415922f));float2 c=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bits[k]));
    z[h*(16/G)+(pack*8+k*2)/G][(pack*8+k*2)%G]=a.x*c.x;
    z[h*(16/G)+(pack*8+k*2+1)/G][(pack*8+k*2+1)%G]=a.y*c.y;
    peak=fmaxf(peak,fmaxf(fabsf(a.x*c.x),fabsf(a.y*c.y)));
   }
  }
 }
 peak=cheap_reduce<true,Threads>(peak,sh);float costs[5]={},steps[5];
 float base_step;
 if(base_clip>0.f){base_step=fmaxf(__fdiv_rn(__fmul_rn(peak,base_clip),7.f),1e-30f);}else{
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
  int g=((i/(16/G))*Threads+j)*(16/G)+(i%(16/G));float v[G],q[G],res[G],best=INFINITY;int bq[G],bc=0;
  #pragma unroll
  for(int k=0;k<G;k++)v[k]=z[i][k]*inv;
  #pragma unroll
  for(int start=0;start<=7;start+=7){
   #pragma unroll
   for(int k=0;k<G;k++){q[k]=fmaxf(-7.f,fminf(7.f,rintf((v[k]-start)*.0625f)));res[k]=v[k]-16*q[k];}
   float c=fmaxf(-7.f,fminf(7.f,rintf(local_sum<G>(res)/G)));
   #pragma unroll
   for(int k=0;k<G;k++){q[k]=fmaxf(-7.f,fminf(7.f,rintf((v[k]-c)*.0625f)));res[k]=v[k]-16*q[k];}
   c=fmaxf(-7.f,fminf(7.f,rintf(local_sum<G>(res)/G)));
   #pragma unroll
   for(int k=0;k<G;k++){float e=v[k]-(16*q[k]+c);res[k]=e*e;}
   float loss=local_sum<G>(res);if(loss<best){best=loss;bc=int(c);
   #pragma unroll
   for(int k=0;k<G;k++)bq[k]=int(q[k]);}
  }
  if(control){bc=0;for(int h=0;h<G;++h)bq[h]=max(-7,min(7,__float2int_rn(v[h]*.0625f)));}
  if(g<NK/G){int sum=0;
   #pragma unroll
   for(int h=0;h<G/8;h++){unsigned word=0;
    #pragma unroll
    for(int k=0;k<8;k++){int q=bq[h*8+k];sum+=q;word|=enc(q)<<(4*k);if(dense)dense[std::int64_t(t)*kt+g*G+h*8+k]=q;}
    *reinterpret_cast<unsigned*>(packed+std::int64_t(t)*kt/2+g*G/2+h*4)=word;
   }
   sums[g]=sum*(16*bs);cc[g]=bc;
  }
 }
 __syncthreads();peak=0;for(int g=j;g<NK/G;g+=Threads)peak=fmaxf(peak,fabsf(sums[g]));peak=cheap_reduce<true,Threads>(peak,sh);
 float cs;
 if(sum_clip>0.f){cs=fmaxf(peak*(sum_clip/7.f),1e-30f);}else{
 int choice=0;
 #pragma unroll
 for(int a=0;a<5;a++){costs[a]=0;float step=fmaxf(peak*((.5f+.125f*a)/7),1e-30f),iv=__frcp_rn(step);steps[a]=step;for(int g=j;g<NK/G;g+=Threads){float q=fmaxf(-7.f,fminf(7.f,rintf(sums[g]*iv))),e=sums[g]-q*step;costs[a]+=e*e;}}
 cheap_sum5<Threads>(costs,sh);choice=0;for(int a=1;a<5;a++)if(costs[a]<costs[choice])choice=a;cs=steps[choice];}
 float ic=__frcp_rn(cs);
 for(int g=j;g<kc;g+=Threads){int q=g<NK/G?max(-7,min(7,__float2int_rn(sums[g]*ic))):0,c=g<NK/G?cc[g]:0;int nq=__shfl_xor_sync(0xffffffffu,q,1),nc=__shfl_xor_sync(0xffffffffu,c,1);if(!(g&1)){packed[std::int64_t(t)*kt/2+(NK+g)/2]=enc(q)|(enc(nq)<<4);packed[std::int64_t(t)*kt/2+(NK+kc+g)/2]=enc(c)|(enc(nc)<<4);}if(dense){dense[std::int64_t(t)*kt+NK+g]=q;dense[std::int64_t(t)*kt+NK+kc+g]=c;}}
 if(!j){scales[t]=256*bs;scales[T+t]=cs;scales[2*T+t]=bs;scales[3*T+t]=256*bs/cs;scales[4*T+t]=cs/bs;}
}
