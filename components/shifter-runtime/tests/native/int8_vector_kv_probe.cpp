// SPDX-License-Identifier: Apache-2.0
// Test-only paged-cache fixture. All numerical operations use public engine Ops.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include "shifter/native/include/shifter_native/ops/softmax_attention.h"
#include "shifter/recipes/types/cuda/native/core/buffer.h"
#include "shifter/recipes/types/cuda/native/core/arena.h"
#include <vector>
#include "shifter/kernels/cuda/softmax_attention/dense/causal_cache/int8/plan.h"
#include <cstring>
namespace py=pybind11;
using namespace shifter_native;
class Cache {
 DeviceContext device{0};int heads,kvheads,capacity,batch,pages,records;KVPageLayout layout;
 DeviceBuffer storage,table;std::vector<std::int64_t> offsets;std::size_t stride;
 PagedKVBatchLayerView view(){
  PagedRecordView r{storage.span(),Tensor(table.span(),DType::I64,{pages,batch}),64};
  return {PagedPlaneView{r,layout.planes[0]},PagedPlaneView{r,layout.planes[1]},
   PagedPlaneView{r,layout.planes[2]},PagedPlaneView{r,layout.planes[3]},256,kvheads,KvCacheStorage::Int8HadamardVector};
 }
public:
 Cache(int qh,int kh,int cap,int b):heads(qh),kvheads(kh),capacity((cap+63)/64*64),batch(b),pages(capacity/64),records(pages*b+2){
  if((qh!=16&&qh!=24)||kh!=(qh==16?2:4)||cap<1||b<1||b>8)throw std::invalid_argument("probe geometry");
  KVPageGeometry g;g.planes={{DType::I8,256,kh},{DType::I8,256,kh},{DType::FP16,1,kh},{DType::FP16,1,kh}};
  layout=plan_kv_page_layout(g);stride=layout.page_bytes+256;
  storage=DeviceBuffer(device.device(),records*stride);table=DeviceBuffer(device.device(),std::size_t(pages)*batch*8);
  offsets.resize(pages*batch);
  for(int row=0;row<batch;++row)for(int p=0;p<pages;++p)offsets[row*pages+p]=std::int64_t(1+row*pages+pages-p-1)*stride;
  table.copy_from_host(offsets.data(),offsets.size()*8);
  CUDA_CHECK(cudaMemset(storage.data(),0xa5,storage.size()));
 }
 py::array_t<std::uint16_t> run(py::array_t<std::uint16_t,py::array::c_style> q,
  py::array_t<std::uint16_t,py::array::c_style> k,py::array_t<std::uint16_t,py::array::c_style> v,
  int first,int width,std::vector<int> valid,bool cached,bool protect_query){
  if(q.size()!=std::int64_t(batch)*width*heads*256||k.size()!=std::int64_t(batch)*width*kvheads*256||v.size()!=k.size()||first<0||width<1||first+width>capacity||valid.size()!=size_t(batch))throw std::invalid_argument("probe operands");
  DeviceBuffer dq(device.device(),q.size()*2),dk(device.device(),k.size()*2),dv(device.device(),v.size()*2),dp(device.device(),std::size_t(batch)*width*4),dr(device.device(),batch*4),dvalid(device.device(),batch*4),dy(device.device(),q.size()*2);
  dq.copy_from_host(q.data(),q.size()*2);dk.copy_from_host(k.data(),k.size()*2);dv.copy_from_host(v.data(),v.size()*2);
  std::vector<int> pos(batch*width),rows(batch);for(int b=0;b<batch;++b){rows[b]=b;for(int t=0;t<width;++t)pos[b*width+t]=valid[b]>0?first+std::min(t,valid[b]-1):0;}
  dp.copy_from_host(pos.data(),pos.size()*4);dr.copy_from_host(rows.data(),rows.size()*4);dvalid.copy_from_host(valid.data(),valid.size()*4);
  Tensor tq(dq.span(),DType::BF16,{256,heads,width,batch}),tk(dk.span(),DType::BF16,{256,kvheads,width,batch}),tv(dv.span(),DType::BF16,{256,kvheads,width,batch}),tp(dp.span(),DType::I32,{width,batch}),tr(dr.span(),DType::I32,{batch}),tvalid(dvalid.span(),DType::I32,{batch}),out(dy.span(),DType::BF16,{256,heads,width,batch});
  const ops::AttentionHeadGeometry geometry{256,heads,kvheads};
  const ops::CausalAttentionExecutionEnvelope envelope{1,unsigned(capacity),protect_query};
  const auto bytes=ops::causal_softmax_attention_workspace_capacity_bytes(geometry,KvCacheStorage::Int8HadamardVector,envelope,batch,width,width,device.execution_view().multiprocessor_count());
  DeviceBuffer scratch(device.device(),std::max(bytes,std::size_t(256)));MemoryArena workspace(scratch.span());
  if(cached){if(batch!=1)throw std::invalid_argument("cached probe is single-sequence");
   auto b=view();PagedKVLayerView single{b.k_pages,b.v_pages,b.k_scale_pages,b.v_scale_pages,256,kvheads,b.storage};
   ops::causal_softmax_attention_cached(tq,tp,geometry,.0625f,single,envelope,workspace,out,device.execution_view());
  }else ops::causal_softmax_attention(tq,tk,tv,tp,tvalid,tr,geometry,.0625f,view(),envelope,workspace,out,device.execution_view());
  device.synchronize();py::array_t<std::uint16_t> result({batch,width,heads,256});dy.copy_to_host(result.mutable_data(),result.size()*2);return result;
 }
 py::dict snapshot(){
  std::vector<unsigned char> host(storage.size());storage.copy_to_host(host.data(),host.size());
  py::array_t<std::int8_t> keys({batch,capacity,kvheads,256}),values({batch,capacity,kvheads,256});
  py::array_t<std::uint16_t> ks({batch,capacity,kvheads}),vs({batch,capacity,kvheads});
  for(int b=0;b<batch;++b)for(int t=0;t<capacity;++t)for(int h=0;h<kvheads;++h){
   const auto rec=offsets[b*pages+t/64];const auto row=t%64;
   const auto dst=(std::int64_t(b)*capacity+t)*kvheads+h;
   for(int plane=0;plane<4;++plane){const auto& l=layout.planes[plane];
    const auto source=rec+l.tensor.region.offset+h*l.head_stride_bytes+row*l.row_stride_bytes();
    if(plane<2)std::memcpy((plane?values.mutable_data():keys.mutable_data())+dst*256,host.data()+source,256);
    else std::memcpy((plane==2?ks.mutable_data():vs.mutable_data())+dst,host.data()+source,2);
   }
  }
  bool guards=true;for(int r=0;r<records;++r)for(std::size_t j=layout.page_bytes;j<stride;++j)guards&=host[r*stride+j]==0xa5;
  for(int r:{0,records-1})for(std::size_t j=0;j<layout.page_bytes;++j)guards&=host[r*stride+j]==0xa5;
  py::dict d;d["k"]=keys;d["v"]=values;d["ks"]=ks;d["vs"]=vs;d["guards"]=guards;return d;
 }
};
PYBIND11_MODULE(_int8_vector_kv_probe,m){
 m.def("partition",[](int heads,int width,int capacity,int sms,int visible){
  const auto p=ops::detail::select_int8_vector_tiled_partition(heads,width,capacity,sms);
  return py::make_tuple(p.capacity,p.target,p.compact_target,p.active(visible));
 });m.def("workspace_bytes",[](int qh,int kh,int lo,int hi,int capacity,int sms){
 return ops::causal_softmax_attention_workspace_capacity_bytes({256,qh,kh},
  KvCacheStorage::Int8HadamardVector,{1,unsigned(capacity)},1,lo,hi,sms);
 });py::class_<Cache>(m,"Cache").def(py::init<int,int,int,int>()).def("run",&Cache::run,
  py::arg("q"),py::arg("k"),py::arg("v"),py::arg("first"),py::arg("width"),py::arg("valid"),
  py::arg("cached"),py::arg("protect_query")=false).def("snapshot",&Cache::snapshot);}
