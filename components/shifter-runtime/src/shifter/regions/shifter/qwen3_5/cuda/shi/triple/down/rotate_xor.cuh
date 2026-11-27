// SPDX-License-Identifier: Apache-2.0
__global__ void rotate_input(const bf* x,const bf* signs,bf* out,int T){
 int lane=threadIdx.x&31,warp=threadIdx.x/32,b=blockIdx.x*(blockDim.x/32)+warp,t=blockIdx.y;if(b>=NK/512)return;
 float v[16];
 #pragma unroll
 for(int i=0;i<8;i++){int k=b*512+i*64+lane*2;unsigned bits=*reinterpret_cast<const unsigned*>(x+t*NK+k)^(*reinterpret_cast<const unsigned*>(signs+k)&0x80008000u);float2 a=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bits));float aa=a.x,bb=a.y;v[2*i]=aa+bb;v[2*i+1]=aa-bb;}
 #pragma unroll
 for(int k=1;k<32;k*=2){
 #pragma unroll
 for(int i=0;i<16;i++){float q=__shfl_xor_sync(0xffffffffu,v[i],k);v[i]=(lane&k)?q-v[i]:v[i]+q;}}
 #pragma unroll
 for(int k=1;k<8;k*=2){
 #pragma unroll
 for(int i=0;i<8;i++)if(!(i&k)){
  float a=v[i*2],b=v[(i+k)*2];v[i*2]=a+b;v[(i+k)*2]=a-b;
  a=v[i*2+1];b=v[(i+k)*2+1];v[i*2+1]=a+b;v[(i+k)*2+1]=a-b;}}
 #pragma unroll
 for(int i=0;i<8;i++){int k=b*512+i*64+lane*2;*reinterpret_cast<__nv_bfloat162*>(out+t*NK+k)=__floats2bfloat162_rn(v[i*2]*.04419417382415922f,v[i*2+1]*.04419417382415922f);}
}
