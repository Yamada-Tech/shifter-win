// SPDX-License-Identifier: Apache-2.0
// Test-only binding for independent prepared-operand verification.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include "shifter/kernels/cuda/linear/pquant/products/products.h"
#include "shifter/recipes/types/cuda/native/core/arena.h"
#include "shifter/recipes/types/cuda/native/core/device.h"
#include "shifter/recipes/types/cuda/native/core/buffer.h"
#include "shifter/recipes/types/cuda/native/core/weight.h"
namespace py=pybind11;using namespace shifter_native;
namespace shifter_native::ops::detail {DeviceBuffer shi4_three_prepare(const Weight&,cudaStream_t);}
py::bytes prepare(py::array_t<uint8_t,py::array::c_style> base,py::array_t<uint8_t,py::array::c_style> corr,py::array_t<uint16_t,py::array::c_style> scales,int n,int k){
 DeviceContext d(0);DeviceBuffer a(d.device(),base.size()),b(d.device(),corr.size()),c(d.device(),scales.size()*2);
 a.copy_from_host(base.data(),base.size());b.copy_from_host(corr.data(),corr.size());c.copy_from_host(scales.data(),scales.size()*2);
 Weight w{};w.device=d.device();w.qtype=QType::PQ_INT4_G8_INT4_BF16;w.n=n;w.k=k;w.qdata=a.data();w.qhigh=b.data();w.scales=c.data();w.rotation_signs=c.data();
 auto aux=ops::detail::shi4_three_prepare(w,d.stream());std::string out(aux.size(),'\0');aux.copy_to_host(out.data(),out.size());return py::bytes(out);
}
void project_g4_e0m3(std::uintptr_t input, std::uintptr_t codes, std::uintptr_t scales,
                     std::uintptr_t signs, std::uintptr_t output, std::uintptr_t scratch,
                     int tokens, int rows, std::size_t scratch_size, std::uintptr_t stream) {
    constexpr int columns = 5120;
    const auto device = Device::cuda(0);
    auto pointer = [](auto value) { return reinterpret_cast<void*>(value); };
    Tensor x(pointer(input), device, DType::BF16, {columns, tokens});
    Tensor y(pointer(output), device, DType::BF16, {rows, tokens});
    Weight weight{};
    weight.k = columns;
    weight.n = rows;
    weight.scales = pointer(scales);
    weight.pre_rotation_scales = pointer(signs);
    weight.rotation_signs = pointer(signs);
    MemoryArena arena({pointer(scratch), scratch_size, device});
    const auto schedule = ops::detail::select_signed_product_schedule(120, {}, ops::detail::signed_product_e0m3);
    if (schedule != SignedProductSchedule::E0M3)
        throw std::runtime_error("probe requires the E0M3 build");
    const SignedProductSlice slice{pointer(codes), rows, 1, 1, .75f, nullptr, false, schedule};
    ops::detail::run_signed_product(x, weight, y, slice, 0, 0, nullptr, arena,
                                    reinterpret_cast<cudaStream_t>(stream));
}

PYBIND11_MODULE(_three_probe, m) {
    m.def("prepare", &prepare);
    m.def("project_g4_e0m3", &project_g4_e0m3);
}
