// SPDX-License-Identifier: Apache-2.0
#include "shifter_quant/cuda/folded_a4_prepare.cuh"

namespace f = shifter_native::ops::detail::folded_a4;

template<class T> struct DeviceBuffer {
    T* data = nullptr;
    ~DeviceBuffer() { if (data) cudaFree(data); }
    cudaError_t allocate(std::size_t count) { return cudaMalloc(&data, count * sizeof(T)); }
    cudaError_t upload(const T* host, std::size_t count) {
        return cudaMemcpy(data, host, count * sizeof(T), cudaMemcpyHostToDevice);
    }
    cudaError_t download(T* host, std::size_t count) {
        return cudaMemcpy(host, data, count * sizeof(T), cudaMemcpyDeviceToHost);
    }
};

extern "C" int folded_prepare(int columns, int tokens, int mode, const f::bf* input,
                              const f::bf* signs, const f::bf* channel0, const f::bf* channel1,
                              float clip0, float clip1, unsigned char* codes, float* scales,
                              float* clips) {
    const bool paired = mode == 1 || mode == 2 || mode == 4;
    const bool dynamic = mode >= 3;
    const int domains = paired ? 2 : 1, group = dynamic ? 4 : 8;
    const auto activation_count = std::size_t(tokens) * columns;
    const auto code_count = std::size_t(domains) * tokens *
                            (columns + ((columns / group + 255) / 256) * 256) / 2;
    DeviceBuffer<f::bf> x, d, c0, c1;
    DeviceBuffer<unsigned char> a;
    DeviceBuffer<float> s, z;

#define CHECK(call) if (const auto error = (call); error != cudaSuccess) return error
    CHECK(x.allocate(activation_count));
    CHECK(d.allocate(columns));
    CHECK(c0.allocate(columns));
    CHECK(c1.allocate(columns));
    CHECK(a.allocate(code_count));
    CHECK(s.allocate(2 * domains * tokens));
    CHECK(z.allocate(tokens));
    CHECK(x.upload(input, activation_count));
    CHECK(d.upload(signs, columns));
    CHECK(c0.upload(channel0, columns));
    CHECK(c1.upload(channel1, columns));
    constexpr int narrow = 32 * f::warp_count<5120>;
    constexpr int wide = 32 * f::warp_count<17408>;
    switch (mode) {
    case 0:
        if (columns == 5120)
            f::prepare<5120, false><<<tokens, narrow>>>(x.data, d.data, c0.data,
                a.data, s.data, z.data, clip0, tokens);
        else
            f::prepare<17408, false><<<tokens, wide>>>(x.data, d.data, c0.data,
                a.data, s.data, z.data, clip0, tokens);
        break;
    case 1:
        f::prepare_pair<false, true><<<dim3(tokens, 2), narrow>>>(x.data, d.data, c0.data,
            c1.data, a.data, s.data, z.data, clip0, clip1, tokens);
        break;
    case 2:
        f::prepare_pair<false, false><<<tokens, narrow>>>(x.data, d.data, c0.data,
            c1.data, a.data, s.data, z.data, clip0, clip1, tokens);
        break;
    case 3:
        if (columns == 5120)
            f::prepare<5120, true><<<tokens, narrow>>>(x.data, d.data, c0.data,
                a.data, s.data, z.data, 0.f, tokens);
        else
            f::prepare<17408, true><<<tokens, wide>>>(x.data, d.data, c0.data,
                a.data, s.data, z.data, 0.f, tokens);
        break;
    case 4:
        f::prepare_pair<true, false><<<tokens, narrow>>>(x.data, d.data, c0.data, c1.data,
            a.data, s.data, z.data, 0.f, 0.f, tokens);
        break;
    default:
        return cudaErrorInvalidValue;
    }
    CHECK(cudaGetLastError());
    CHECK(a.download(codes, code_count));
    CHECK(s.download(scales, 2 * domains * tokens));
    CHECK(z.download(clips, tokens));
#undef CHECK
    return cudaSuccess;
}
