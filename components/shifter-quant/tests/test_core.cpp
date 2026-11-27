// SPDX-License-Identifier: Apache-2.0
#include "shifter_quant/shifter_quant.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#define CHECK(x)                                                                                   \
    do {                                                                                           \
        if (!(x))                                                                                  \
            throw std::runtime_error(std::string(__FILE__) + ":" + std::to_string(__LINE__) +      \
                                     ": " #x);                                                     \
    } while (0)
namespace {
const shq_codec all[] = {SHQ_SHI4_G8_V1, SHQ_SQ4_G8_A1S1_V1, SHQ_SQ5_G8_A1S1_V1,
                         SHQ_SQ6_G8_A1S1_V1};
shq_codec_info info(shq_codec c) {
    shq_codec_info result{};
    result.struct_size = sizeof(result);
    CHECK(shq_get_codec_info(c, &result) == SHQ_OK);
    return result;
}
size_t packed_size(shq_codec c, size_t rows, size_t cols) {
    size_t bytes = 0;
    CHECK(shq_packed_size(c, rows, cols, &bytes) == SHQ_OK);
    return bytes;
}
// Independent scalar arithmetic, intentionally separate from library helpers.
int oracle(shq_codec c, int q, int r) {
    if (c == SHQ_SHI4_G8_V1)
        return std::max(-128, std::min(127, 16 * q + r));
    return (2 * q + r % 2) * (r >= 2 ? 2 : 1);
}
bool near(float a, double b, double tolerance = 4e-5) {
    return std::abs(static_cast<double>(a) - b) <= tolerance * std::max(1.0, std::abs(b));
}
std::vector<uint8_t> hex(const std::string &s) {
    CHECK(s.size() % 2 == 0);
    std::vector<uint8_t> result;
    for (size_t i = 0; i < s.size(); i += 2)
        result.push_back(static_cast<uint8_t>(std::stoul(s.substr(i, 2), nullptr, 16)));
    return result;
}
void golden_blocks() {
    std::ifstream f(std::string(SHQ_FIXTURE_DIR) + "/codec_blocks.txt");
    CHECK(f.good());
    std::string line;
    size_t tested = 0;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#')
            continue;
        std::istringstream row(line);
        std::string name, word;
        unsigned bits = 0, sign = 0;
        row >> name >> bits >> sign >> word;
        CHECK(!row.fail());
        CHECK(tested < 4);
        auto c = all[tested++];
        auto ci = info(c);
        CHECK(name == ci.name && bits == ci.base_bits && sign == ci.group_signed);
        std::vector<int8_t> q(32), r(4);
        for (int i = 0; i < 32; ++i)
            q[i] = static_cast<int8_t>(i % (1 << bits) - (1 << (bits - 1)));
        if (sign)
            r = {-8, -1, 0, 7};
        else
            r = {0, 1, 2, 3};
        const auto expected = hex(word);
        std::vector<uint8_t> packed(ci.block_bytes);
        CHECK(shq_pack(c, 1, 32, q.data(), q.size(), r.data(), r.size(), packed.data(),
                       packed.size()) == SHQ_OK);
        CHECK(packed == expected);
        std::vector<int8_t> oq(32), orr(4), p(32);
        CHECK(shq_unpack(c, 1, 32, expected.data(), expected.size(), oq.data(), oq.size(),
                         orr.data(), orr.size()) == SHQ_OK);
        CHECK(oq == q && orr == r);
        CHECK(shq_decode_i8(c, 1, 32, expected.data(), expected.size(), p.data(), p.size()) ==
              SHQ_OK);
        for (size_t i = 0; i < 32; ++i)
            CHECK(p[i] == oracle(c, q[i], r[i / 8]));
    }
    CHECK(tested == 4);
}
void exhaustive_codes() {
    for (auto c : all) {
        const auto ci = info(c);
        const int count = 1 << ci.base_bits;
        const int rmin = ci.group_signed ? -8 : 0, rmax = ci.group_signed ? 7 : 3;
        for (int rvalue = rmin; rvalue <= rmax; ++rvalue) {
            const size_t rows = static_cast<size_t>(count), cols = 64;
            std::vector<int8_t> q(rows * cols), r(rows * cols / 8, static_cast<int8_t>(rvalue));
            for (size_t row = 0; row < rows; ++row)
                for (size_t col = 0; col < cols; ++col)
                    q[row * cols + col] =
                        static_cast<int8_t>(static_cast<int>((row + col) % rows) - count / 2);
            std::vector<uint8_t> packed(packed_size(c, rows, cols));
            CHECK(shq_pack(c, rows, cols, q.data(), q.size(), r.data(), r.size(), packed.data(),
                           packed.size()) == SHQ_OK);
            std::vector<int8_t> p(q.size()), oq(q.size()), orr(r.size());
            CHECK(shq_decode_i8(c, rows, cols, packed.data(), packed.size(), p.data(), p.size()) ==
                  SHQ_OK);
            CHECK(shq_unpack(c, rows, cols, packed.data(), packed.size(), oq.data(), oq.size(),
                             orr.data(), orr.size()) == SHQ_OK);
            CHECK(q == oq && r == orr);
            for (size_t i = 0; i < q.size(); ++i)
                CHECK(p[i] == oracle(c, q[i], r[i / 8]));
            // Check bit positions without calling a production inverse codec.
            for (size_t block = 0; block < q.size() / 32; ++block) {
                for (size_t i = 0; i < 32; ++i) {
                    unsigned encoded = 0;
                    for (unsigned bit = 0; bit < ci.base_bits; ++bit) {
                        size_t b = i * ci.base_bits + bit;
                        encoded |= ((packed[block * ci.block_bytes + b / 8] >> (b % 8)) & 1u)
                                   << bit;
                    }
                    CHECK(encoded ==
                          (static_cast<unsigned>(q[block * 32 + i]) & ((1u << ci.base_bits) - 1)));
                }
            }
        }
    }
}
void codec_errors() {
    size_t bytes = 123;
    CHECK(shq_packed_size(static_cast<shq_codec>(0), 1, 32, &bytes) == SHQ_UNSUPPORTED &&
          bytes == 123);
    CHECK(shq_packed_size(SHQ_SHI4_G8_V1, 0, 32, &bytes) == SHQ_INVALID_ARGUMENT);
    CHECK(shq_packed_size(SHQ_SHI4_G8_V1, 1, 31, &bytes) == SHQ_INVALID_ARGUMENT);
    CHECK(shq_packed_size(SHQ_SHI4_G8_V1, std::numeric_limits<size_t>::max(), 32, &bytes) ==
          SHQ_SIZE_OVERFLOW);
    CHECK(shq_packed_size(SHQ_SHI4_G8_V1, 1, 32, nullptr) == SHQ_INVALID_ARGUMENT);
    shq_codec_info bad{};
    CHECK(shq_get_codec_info(SHQ_SHI4_G8_V1, &bad) == SHQ_INVALID_ARGUMENT);
    std::vector<int8_t> q(32), r(4), out(32, 42);
    std::vector<uint8_t> p(18, 0xa5);
    auto before = p;
    q[31] = 8;
    CHECK(shq_pack(SHQ_SHI4_G8_V1, 1, 32, q.data(), 32, r.data(), 4, p.data(), p.size()) ==
              SHQ_OUT_OF_RANGE &&
          p == before);
    q[31] = 0;
    r[3] = -1;
    CHECK(shq_pack(SHQ_SQ4_G8_A1S1_V1, 1, 32, q.data(), 32, r.data(), 4, p.data(), p.size()) ==
              SHQ_OUT_OF_RANGE &&
          p == before);
    r[3] = 0;
    CHECK(shq_pack(SHQ_SHI4_G8_V1, 1, 32, q.data(), 32, r.data(), 4, p.data(), 17) ==
              SHQ_BUFFER_TOO_SMALL &&
          p == before);
    CHECK(shq_decode_i8(SHQ_SHI4_G8_V1, 1, 32, p.data(), 17, out.data(), 32) ==
          SHQ_INVALID_ARGUMENT);
    CHECK(shq_decode_i8(SHQ_SHI4_G8_V1, 1, 32, p.data(), 18, out.data(), 31) ==
          SHQ_BUFFER_TOO_SMALL);
    CHECK(std::all_of(out.begin(), out.end(), [](int v) { return v == 42; }));
    CHECK(shq_pack(SHQ_SHI4_G8_V1, 1, 32, q.data(), 32, r.data(), 4,
                   reinterpret_cast<uint8_t *>(q.data()), 32) == SHQ_INVALID_ARGUMENT);
    CHECK(shq_unpack(SHQ_SHI4_G8_V1, 1, 32, p.data(), 18, q.data(), 32, q.data(), 4) ==
          SHQ_INVALID_ARGUMENT);
    CHECK(shq_decode_i8(SHQ_SHI4_G8_V1, 1, 32, p.data(), 18, reinterpret_cast<int8_t *>(p.data()),
                        32) == SHQ_INVALID_ARGUMENT);
}
unsigned parity(size_t x) {
    unsigned p = 0;
    while (x) {
        p ^= static_cast<unsigned>(x & 1u);
        x >>= 1;
    }
    return p;
}
double walsh(const float *x, const uint16_t *signs, size_t col, bool inverse) {
    double sum = 0;
    for (size_t j = 0; j < 512; ++j) {
        double v = x[j];
        if (!inverse && signs[j] == 0xbf80)
            v = -v;
        sum += parity(j & col) ? -v : v;
    }
    sum /= std::sqrt(512.0);
    return inverse && signs[col] == 0xbf80 ? -sum : sum;
}
void hadamard() {
    const size_t rows = 2, k = 1024, count = rows * k;
    std::vector<float> x(count), out(count), restored(count);
    std::vector<uint16_t> signs(k);
    for (size_t i = 0; i < count; ++i)
        x[i] = static_cast<float>(static_cast<int>(i % 47) - 23) / 8;
    for (size_t i = 0; i < k; ++i)
        signs[i] = (i % 7 < 3) ? 0xbf80 : 0x3f80;
    CHECK(shq_h512_f32(rows, k, x.data(), count, signs.data(), k, out.data(), count, SHQ_FORWARD) ==
          SHQ_OK);
    for (size_t row = 0; row < rows; ++row)
        for (size_t block = 0; block < k; block += 512)
            for (size_t i = 0; i < 512; ++i)
                CHECK(near(out[row * k + block + i],
                           walsh(x.data() + row * k + block, signs.data() + block, i, false)));
    CHECK(shq_h512_f32(rows, k, out.data(), count, signs.data(), k, restored.data(), count,
                       SHQ_INVERSE) == SHQ_OK);
    for (size_t i = 0; i < count; ++i)
        CHECK(near(restored[i], x[i]));
    auto inplace = x;
    CHECK(shq_h512_f32(rows, k, inplace.data(), count, signs.data(), k, inplace.data(), count,
                       SHQ_FORWARD) == SHQ_OK);
    CHECK(inplace == out);
    std::fill(out.begin(), out.end(), 123);
    signs.back() = 0;
    CHECK(shq_h512_f32(rows, k, x.data(), count, signs.data(), k, out.data(), count, SHQ_FORWARD) ==
          SHQ_INVALID_ARGUMENT);
    signs.back() = 0x3f80;
    x.back() = std::numeric_limits<float>::quiet_NaN();
    CHECK(shq_h512_f32(rows, k, x.data(), count, signs.data(), k, out.data(), count, SHQ_FORWARD) ==
          SHQ_NONFINITE);
    std::fill(x.begin(), x.end(), std::numeric_limits<float>::max());
    std::fill(signs.begin(), signs.end(), 0x3f80);
    CHECK(shq_h512_f32(rows, k, x.data(), count, signs.data(), k, out.data(), count, SHQ_FORWARD) ==
          SHQ_NONFINITE);
    CHECK(std::all_of(out.begin(), out.end(), [](float v) { return v == 123; }));
    CHECK(shq_h512_f32(1, 511, x.data(), 511, signs.data(), 511, out.data(), 511, SHQ_FORWARD) ==
          SHQ_INVALID_ARGUMENT);
    CHECK(shq_h512_f32(1, 512, x.data(), 512, signs.data(), 512, x.data() + 1, 512, SHQ_FORWARD) ==
          SHQ_INVALID_ARGUMENT);
    CHECK(shq_h512_f32(std::numeric_limits<size_t>::max(), 512, x.data(), count, signs.data(), k,
                       out.data(), count, SHQ_FORWARD) == SHQ_SIZE_OVERFLOW);
}
void dequantization() {
    constexpr size_t n = 3, k = 512, count = n * k;
    for (auto codec : all) {
        auto ci = info(codec);
        std::vector<int8_t> q(count), r(count / 8);
        for (size_t i = 0; i < count; ++i)
            q[i] = static_cast<int8_t>(static_cast<int>(i % (1 << ci.base_bits)) -
                                       (1 << (ci.base_bits - 1)));
        for (size_t i = 0; i < r.size(); ++i)
            r[i] = static_cast<int8_t>(ci.group_signed ? static_cast<int>(i % 16) - 8
                                                       : static_cast<int>(i % 4));
        std::vector<uint8_t> packed(packed_size(codec, n, k));
        CHECK(shq_pack(codec, n, k, q.data(), count, r.data(), r.size(), packed.data(),
                       packed.size()) == SHQ_OK);
        uint16_t co[] = {0x3f00, 0xbf80, 0x4000}; // .5, -1, 2
        std::vector<uint16_t> scale_in(2 * k), signs(k);
        for (size_t i = 0; i < k; ++i) {
            scale_in[i] = i % 2 ? 0x3f80 : 0x4000;
            scale_in[k + i] = i % 3 ? 0x3f00 : 0x3f80;
            signs[i] = i % 5 ? 0xbf80 : 0x3f80;
        }
        shq_scale_segment segs[] = {{0, 1, 1}, {1, 3, 0}};
        shq_matrix_view m{};
        m.struct_size = sizeof(m);
        m.codec = codec;
        m.rows = n;
        m.columns = k;
        m.data = packed.data();
        m.data_bytes = packed.size();
        m.scale_out = co;
        m.scale_out_count = n;
        m.scale_in = scale_in.data();
        m.scale_in_rows = 2;
        m.scale_in_count = scale_in.size();
        m.segments = segs;
        m.segment_count = 2;
        std::vector<float> plain(count), rotated(count), target(count);
        for (size_t row = 0; row < n; ++row)
            for (size_t col = 0; col < k; ++col) {
                float gain = row == 0 ? .5f : row == 1 ? -1.f : 2.f;
                float in = row == 0 ? (col % 3 ? .5f : 1.f) : (col % 2 ? 1.f : 2.f);
                target[row * k + col] =
                    static_cast<float>(oracle(codec, q[row * k + col], r[(row * k + col) / 8])) *
                    gain * in;
            }
        CHECK(shq_dequantize_f32(&m, plain.data(), count) == SHQ_OK && plain == target);
        m.signs = signs.data();
        m.signs_count = k;
        CHECK(shq_dequantize_f32(&m, rotated.data(), count) == SHQ_OK);
        for (size_t row = 0; row < n; ++row)
            for (size_t col = 0; col < k; ++col)
                CHECK(near(rotated[row * k + col],
                           walsh(target.data() + row * k, signs.data(), col, true)));
        std::fill(rotated.begin(), rotated.end(), 123);
        segs[1].row_begin = 2;
        CHECK(shq_dequantize_f32(&m, rotated.data(), count) == SHQ_INVALID_ARGUMENT);
        segs[1].row_begin = 1;
        signs.back() = 0;
        CHECK(shq_dequantize_f32(&m, rotated.data(), count) == SHQ_INVALID_ARGUMENT);
        signs.back() = 0x3f80;
        scale_in.back() = 0x7fc0;
        CHECK(shq_dequantize_f32(&m, rotated.data(), count) == SHQ_NONFINITE);
        CHECK(std::all_of(rotated.begin(), rotated.end(), [](float v) { return v == 123; }));
        scale_in.back() = 0x3f80;
        m.scale_in_rows = std::numeric_limits<size_t>::max();
        CHECK(shq_dequantize_f32(&m, rotated.data(), count) == SHQ_SIZE_OVERFLOW);
        m.scale_in_rows = 2;
        co[0] = 0x7f7f;
        scale_in[k] = 0x7f7f;
        CHECK(shq_dequantize_f32(&m, rotated.data(), count) == SHQ_NONFINITE);
        CHECK(std::all_of(rotated.begin(), rotated.end(), [](float v) { return v == 123; }));
        co[0] = 0x3f00;
        scale_in[k] = 0x3f80;
        CHECK(shq_dequantize_f32(&m, rotated.data(), count - 1) == SHQ_BUFFER_TOO_SMALL);
        CHECK(shq_dequantize_f32(nullptr, rotated.data(), count) == SHQ_INVALID_ARGUMENT);
    }
}
void matrix_validation() {
    std::vector<uint8_t> data(512, 0);
    std::vector<uint16_t> ci(512, 0x7f7f), co(1, 0x7f7f), signs(512, 0x3f80);
    shq_scale_segment segment{0, 1, 0};
    shq_matrix_view m{};
    m.struct_size = sizeof(m);
    m.codec = SHQ_INT8_CHANNEL_V1;
    m.rows = 1;
    m.columns = 512;
    m.data = data.data();
    m.data_bytes = data.size();
    m.scale_out = co.data();
    m.scale_out_count = 1;
    m.scale_in = ci.data();
    m.scale_in_count = ci.size();
    m.scale_in_rows = 1;
    m.segments = &segment;
    m.segment_count = 1;
    m.signs = signs.data();
    m.signs_count = 512;
    CHECK(shq_validate_matrix(&m) == SHQ_OK);
    data[0] = 1;
    CHECK(shq_validate_matrix(&m) == SHQ_NONFINITE);
    data[0] = 0;
    ci[0] = 0x7f80;
    CHECK(shq_validate_matrix(&m) == SHQ_NONFINITE);
    ci[0] = 0x3f80;
    m.signs_count = 511;
    CHECK(shq_validate_matrix(&m) == SHQ_INVALID_ARGUMENT);
    m.signs_count = 512;
    auto saved = m.scale_in_rows;
    m.scale_in_rows = std::numeric_limits<size_t>::max();
    CHECK(shq_validate_matrix(&m) == SHQ_SIZE_OVERFLOW);
    m.scale_in_rows = saved;
    CHECK(shq_validate_matrix(nullptr) == SHQ_INVALID_ARGUMENT);
}

} // namespace
int main() {
    try {
        golden_blocks();
        exhaustive_codes();
        codec_errors();
        hadamard();
        dequantization();
        matrix_validation();
        std::cout << "PASS: fixed codec bytes, exhaustive operands, H512, scales/segments and "
                     "rejection contracts\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
