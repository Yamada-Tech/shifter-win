// Compile with nvcc -std=c++20 -arch=sm_86 -I src tests/native/ampere_shi4_projection.cu
#include "shifter/kernels/cuda/linear/pquant/ampere_a4_kernels.cuh"
#include <vector>
#include <cstdio>
#include <cmath>
#include <cstdlib>
using namespace shifter_native::ops::detail::ampere_shi4;
#define CHECK(call) do {auto e=(call);if(e!=cudaSuccess){fprintf(stderr,"%s\n",cudaGetErrorString(e));return 1;}}while(0)
int signed4(unsigned q){return (int(q)^8)-8;}
int main(){
 constexpr int n=256,k=512,t=19,kt=k+k/8;
 std::vector<unsigned char> a(2*t*kt/2),w(n*k/2),r(n*k/16);
 for(size_t i=0;i<a.size();++i){int lo=int(i*7%15)-7,hi=int(i*13%15)-7;a[i]=(lo&15)|((hi&15)<<4);}
 for(size_t i=0;i<w.size();++i)w[i]=(i*73+17)%256;
 for(size_t i=0;i<r.size();++i)r[i]=(i*37+9)%256;
 std::vector<__nv_bfloat16> panels(2*(128+k),__float2bfloat16(1));
 std::vector<float> scales(4*t),out(n*t);
 for(int i=0;i<4*t;++i)scales[i]=.0625f*(1+i%4);
 Scratch s{};unsigned char *dw,*dr;__nv_bfloat16* dp;
 CHECK(cudaMalloc(&s.codes,a.size()));CHECK(cudaMalloc(&s.scale,scales.size()*4));CHECK(cudaMalloc(&s.result,out.size()*4));CHECK(cudaMalloc(&dw,w.size()));CHECK(cudaMalloc(&dr,r.size()));CHECK(cudaMalloc(&dp,panels.size()*2));
 CHECK(cudaMemcpy(s.codes,a.data(),a.size(),cudaMemcpyHostToDevice));CHECK(cudaMemcpy(s.scale,scales.data(),scales.size()*4,cudaMemcpyHostToDevice));CHECK(cudaMemcpy(dw,w.data(),w.size(),cudaMemcpyHostToDevice));CHECK(cudaMemcpy(dr,r.data(),r.size(),cudaMemcpyHostToDevice));CHECK(cudaMemcpy(dp,panels.data(),panels.size()*2,cudaMemcpyHostToDevice));
 product<<<dim3(n/8,(t+15)/16),32>>>(s,dw,dr,dp,n,k,t,2);CHECK(cudaDeviceSynchronize());CHECK(cudaMemcpy(out.data(),s.result,out.size()*4,cudaMemcpyDeviceToHost));
 for(int token=0;token<t;++token)for(int row=0;row<n;++row){int sums[2]={};for(int pass=0;pass<2;++pass){int width=pass?k/8:k;auto& weight=pass?r:w;for(int col=0;col<width;++col){int ac=signed4((a[((row/128)*t+token)*kt/2+(pass?k/2:0)+col/2]>>((col%2)*4))&15);int wc=signed4((weight[row*width/2+col/2]>>((col%2)*4))&15);sums[pass]+=ac*std::max(-7,wc);}}float expected=sums[0]*scales[(row/128)*2*t+token]+sums[1]*scales[((row/128)*2+1)*t+token];if(out[token*n+row]!=expected){fprintf(stderr,"mismatch t%d r%d: %.9g != %.9g\n",token,row,out[token*n+row],expected);return 2;}}
 puts("SM86 SHI4 base plus grouped-correction native INT4 products: exact match (including -8 saturation and token tail)");

 // Validate production rotation and clipping/rounding against scalar CPU math.
 std::vector<__nv_bfloat16> input(t*k),sign(k);
 for(int i=0;i<t*k;++i)input[i]=__float2bfloat16(float((i*29)%101-50)/16.f);
 for(int i=0;i<k;++i)sign[i]=__float2bfloat16(i%3?-1.f:1.f);
 for(int d=0;d<2;++d)for(int c=0;c<k;++c)panels[d*(128+k)+128+c]=__float2bfloat16(.5f+float((c+d)%5)/8.f);
 __nv_bfloat16 *dx,*ds;CHECK(cudaMalloc(&dx,input.size()*2));CHECK(cudaMalloc(&ds,sign.size()*2));CHECK(cudaMalloc(&s.rot,t*k*4));
 CHECK(cudaMemcpy(dx,input.data(),input.size()*2,cudaMemcpyHostToDevice));CHECK(cudaMemcpy(ds,sign.data(),sign.size()*2,cudaMemcpyHostToDevice));CHECK(cudaMemcpy(dp,panels.data(),panels.size()*2,cudaMemcpyHostToDevice));
 rotate<<<dim3(k/512,t),512>>>(dx,ds,s.rot,k);
 prepare<<<dim3(t,2),256>>>(s,dp,n,k,t,.75f,.875f);CHECK(cudaDeviceSynchronize());
 CHECK(cudaMemcpy(a.data(),s.codes,a.size(),cudaMemcpyDeviceToHost));CHECK(cudaMemcpy(scales.data(),s.scale,scales.size()*4,cudaMemcpyDeviceToHost));
 std::vector<float> rotated(t*k);
 for(int token=0;token<t;++token){auto* v=rotated.data()+token*k;for(int c=0;c<k;++c)v[c]=__bfloat162float(input[token*k+c])*__bfloat162float(sign[c]);for(int step=1;step<512;step*=2)for(int start=0;start<k;start+=2*step)for(int j=0;j<step;++j){float lo=v[start+j],hi=v[start+j+step];v[start+j]=lo+hi;v[start+j+step]=lo-hi;}for(int c=0;c<k;++c)v[c]*=.04419417382415922f;
  for(int d=0;d<2;++d){std::vector<int> codes(k);float maximum=0;for(int c=0;c<k;++c)maximum=std::max(maximum,std::abs(v[c]*__bfloat162float(panels[d*(128+k)+128+c])));float scale=std::max(maximum*(d?.875f:.75f)/7.f,1.e-30f),group_peak=0;
   for(int c=0;c<k;++c){codes[c]=std::max(-7,std::min(7,int(std::nearbyint(v[c]*__bfloat162float(panels[d*(128+k)+128+c])/scale))));int actual=signed4((a[(d*t+token)*kt/2+c/2]>>((c%2)*4))&15);if(actual!=codes[c]){fprintf(stderr,"base preparation mismatch\n");return 3;}}
   for(int g=0;g<k/8;++g){int sum=0;for(int h=0;h<8;++h)sum+=codes[g*8+h];group_peak=std::max(group_peak,std::abs(sum*scale));}float gs=std::max(group_peak/7.f,1.e-30f);
   if(scales[d*2*t+token]!=16*scale||scales[(d*2+1)*t+token]!=gs){fprintf(stderr,"scale mismatch\n");return 4;}
   for(int g=0;g<k/8;++g){int sum=0;for(int h=0;h<8;++h)sum+=codes[g*8+h];int expected=std::max(-7,std::min(7,int(std::nearbyint(sum*scale/gs))));int actual=signed4((a[(d*t+token)*kt/2+k/2+g/2]>>((g%2)*4))&15);if(actual!=expected){fprintf(stderr,"correction preparation mismatch\n");return 5;}}
  }
 }
 puts("H512 rotation, both scale domains, clipping, base and grouped quantization: exact CPU match");
 // Exercise both native output boundaries with independently constructed floats.
 for(int i=0;i<n*t;++i)out[i]=float((i*19)%41-20)/8.f;
 CHECK(cudaMemcpy(s.result,out.data(),out.size()*4,cudaMemcpyHostToDevice));__nv_bfloat16* dy;CHECK(cudaMalloc(&dy,out.size()*2));std::vector<__nv_bfloat16> y(n*t,__float2bfloat16(.5f));
 CHECK(cudaMemcpy(dy,y.data(),y.size()*2,cudaMemcpyHostToDevice));finish<<<(n*t+255)/256,256>>>(s.result,dy,n,t,1);CHECK(cudaDeviceSynchronize());CHECK(cudaMemcpy(y.data(),dy,y.size()*2,cudaMemcpyDeviceToHost));for(int i=0;i<n*t;++i)if(__bfloat162float(y[i])!=__bfloat162float(__float2bfloat16(out[i]+.5f)))return 6;
 finish<<<(n*t/2+255)/256,256>>>(s.result,dy,n,t,2);CHECK(cudaDeviceSynchronize());CHECK(cudaMemcpy(y.data(),dy,n*t,cudaMemcpyDeviceToHost));for(int i=0;i<n*t/2;++i){float v=out[(i/(n/2))*n+i%(n/2)],u=out[(i/(n/2))*n+n/2+i%(n/2)];float expected=__bfloat162float(__float2bfloat16(v/(1.f+std::exp(-v))*u));if(std::abs(__bfloat162float(y[i])-expected)>1.e-6f)return 7;}
 puts("Residual-add and SwiGLU output boundaries: BF16 CPU match");CHECK(cudaFree(dx));CHECK(cudaFree(ds));CHECK(cudaFree(s.rot));CHECK(cudaFree(dy));
 CHECK(cudaFree(s.codes));CHECK(cudaFree(s.scale));CHECK(cudaFree(s.result));CHECK(cudaFree(dw));CHECK(cudaFree(dr));CHECK(cudaFree(dp));
}
