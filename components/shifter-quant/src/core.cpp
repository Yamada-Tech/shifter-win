// SPDX-License-Identifier: Apache-2.0
#include "shifter_quant/shifter_quant.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <vector>

namespace {
constexpr shq_codec_info codecs[] = {
    {sizeof(shq_codec_info), "shi4-g8-v1", 4, 8, 4, 1, 32, 18, 4, 0, 0, 1, -128, 127},
    {sizeof(shq_codec_info), "sq4-g8-a1s1-v1", 4, 8, 2, 0, 32, 17, 1, 1, 0, 0, 0, 0},
    {sizeof(shq_codec_info), "sq5-g8-a1s1-v1", 5, 8, 2, 0, 32, 21, 1, 1, 0, 0, 0, 0},
    {sizeof(shq_codec_info), "sq6-g8-a1s1-v1", 6, 8, 2, 0, 32, 25, 1, 1, 0, 0, 0, 0},
    {sizeof(shq_codec_info), "sq4-g16-a2s2-msb-v1", 4, 16, 4, 0, 32, 17, 2, 2, 1, 0, 0, 0},
    {sizeof(shq_codec_info), "sq5-g16-a2s2-msb-v1", 5, 16, 4, 0, 32, 21, 2, 2, 2, 0, 0, 0},
    {sizeof(shq_codec_info), "shi2-g4-int2-v1", 2, 4, 2, 1, 32, 10, 2, 0, 0, 0, 0, 0},
    {sizeof(shq_codec_info), "shi3-g2-int1-v1", 3, 2, 1, 1, 32, 14, 1, 0, 0, 0, 0, 0},
    {sizeof(shq_codec_info), "shi4-g4-int2-v1", 4, 4, 2, 1, 32, 18, 2, 0, 0, 1, -32, 31},
    {sizeof(shq_codec_info), "shi5-g4-int2-v1", 5, 4, 2, 1, 32, 22, 2, 0, 0, 0, 0, 0},
    {sizeof(shq_codec_info), "shi6-g4-int2-v1", 6, 4, 2, 1, 32, 26, 2, 0, 0, 1, -128, 127},
    {sizeof(shq_codec_info), "int8-channel-v1", 8, 1, 0, 0, 32, 32, 0, 0, 0, 0, 0, 0}};
constexpr uint64_t codec_tag = uint64_t(0x5351) << 48;
uint64_t encode_format(const shq_format &f) {
    unsigned log = 0;
    for (unsigned g = f.group_size; g > 1; g >>= 1)
        ++log;
    return codec_tag | uint64_t(f.base_bits) | (uint64_t(log) << 3) |
           (uint64_t(f.append_bits) << 7) | (uint64_t(f.shift_bits) << 10) |
           (uint64_t(f.group_signed) << 12) | (uint64_t(f.drop_lsb_bits) << 13) |
           (uint64_t(f.saturate) << 18) | (uint64_t(uint8_t(f.clamp_min)) << 19) |
           (uint64_t(uint8_t(f.clamp_max)) << 27);
}
bool resolve_format(shq_format &f, shq_codec_info &result) {
    if (f.struct_size != sizeof(f) || f.base_bits < 2 || f.base_bits > 6 || !f.group_size ||
        f.group_size > 4096 || (f.group_size & (f.group_size - 1)) || f.append_bits > 4 ||
        f.shift_bits > 3 || f.append_bits + f.shift_bits > 7 || f.group_signed > 1 ||
        f.saturate > 1 || (f.group_signed && (!f.append_bits || f.shift_bits)))
        return false;
    if (f.drop_lsb_bits == SHQ_AUTO_DROP) {
        int drop = int(f.base_bits + f.append_bits + ((1u << f.shift_bits) - 1)) - 8;
        f.drop_lsb_bits = unsigned(std::max(0, drop));
    }
    if (f.drop_lsb_bits > 24)
        return false;
    if (f.saturate) {
        if (f.clamp_min < -128 || f.clamp_max > 127 || f.clamp_min >= f.clamp_max)
            return false;
    } else if (f.clamp_min || f.clamp_max)
        return false;
    int qmin = -(1 << (f.base_bits - 1)), qmax = -qmin - 1;
    int rmin = f.group_signed ? -(1 << (f.append_bits - 1)) : 0;
    int rmax = f.group_signed ? -rmin - 1 : (1 << (f.append_bits + f.shift_bits)) - 1;
    for (int state = rmin; state <= rmax; ++state)
        for (int q : {qmin, qmax}) {
            int64_t value;
            if (f.shift_bits)
                value = (int64_t(q) * (int64_t(1) << f.append_bits) +
                         (state & ((1 << f.append_bits) - 1))) *
                        (int64_t(1) << (state >> f.append_bits));
            else
                value = int64_t(q) * (int64_t(1) << f.append_bits) + state;
            int64_t divisor = int64_t(1) << f.drop_lsb_bits;
            value = value >= 0 ? value / divisor : -((-value + divisor - 1) / divisor);
            if (f.saturate)
                value = std::max(int64_t(f.clamp_min), std::min(int64_t(f.clamp_max), value));
            if (value < -128 || value > 127)
                return false;
        }
    result = {};
    result.struct_size = sizeof(result);
    result.name = f.shift_bits ? "sq-parameters-v1" : "shi-parameters-v1";
    result.base_bits = f.base_bits;
    result.group_size = f.group_size;
    result.group_bits = f.append_bits + f.shift_bits;
    result.group_signed = f.group_signed;
    result.append_bits = f.append_bits;
    result.shift_bits = f.shift_bits;
    result.drop_lsb_bits = f.drop_lsb_bits;
    result.saturate = f.saturate;
    result.clamp_min = f.clamp_min;
    result.clamp_max = f.clamp_max;
    result.block_elements = std::max(32u, f.group_size);
    result.block_bytes = result.block_elements * f.base_bits / 8 +
                         (result.block_elements / f.group_size * result.group_bits + 7) / 8;
    return true;
}
const shq_codec_info *lookup(shq_codec codec) {
    if (codec >= 1 && codec <= sizeof(codecs) / sizeof(codecs[0]))
        return &codecs[codec - 1];
    if ((codec >> 48) != 0x5351)
        return nullptr;
    shq_format f{};
    f.struct_size = sizeof(f);
    f.base_bits = codec & 7;
    f.group_size = 1u << ((codec >> 3) & 15);
    f.append_bits = (codec >> 7) & 7;
    f.shift_bits = (codec >> 10) & 3;
    f.group_signed = (codec >> 12) & 1;
    f.drop_lsb_bits = (codec >> 13) & 31;
    f.saturate = (codec >> 18) & 1;
    auto signed_byte = [](uint64_t x) {
        int v = int(x & 255);
        return v >= 128 ? v - 256 : v;
    };
    f.clamp_min = signed_byte(codec >> 19);
    f.clamp_max = signed_byte(codec >> 27);
    thread_local shq_codec_info value;
    if (!resolve_format(f, value) || encode_format(f) != codec)
        return nullptr;
    return &value;
}
bool mul(size_t a, size_t b, size_t &out) {
    if (b && a > std::numeric_limits<size_t>::max() / b)
        return false;
    out = a * b;
    return true;
}
shq_status geometry(const shq_codec_info *info, size_t rows, size_t columns, size_t &count,
                    size_t &bytes) {
    if (!info)
        return SHQ_UNSUPPORTED;
    if (!rows || !columns || columns % info->block_elements)
        return SHQ_INVALID_ARGUMENT;
    if (!mul(rows, columns, count) || !mul(count / info->block_elements, info->block_bytes, bytes))
        return SHQ_SIZE_OVERFLOW;
    return SHQ_OK;
}
bool overlap(const void *a, size_t na, const void *b, size_t nb) {
    if (!na || !nb)
        return false;
    const auto x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
    return x <= y ? y - x < na : x - y < nb;
}
unsigned read_field(const uint8_t *p, size_t index, unsigned width) {
    const size_t bit = index * width;
    unsigned v = p[bit / 8];
    if (bit % 8 + width > 8)
        v |= static_cast<unsigned>(p[bit / 8 + 1]) << 8;
    return (v >> (bit % 8)) & ((1u << width) - 1u);
}
void write_field(uint8_t *p, size_t index, unsigned width, unsigned value) {
    const size_t bit = index * width;
    const unsigned v = (value & ((1u << width) - 1u)) << (bit % 8);
    p[bit / 8] |= static_cast<uint8_t>(v);
    if (bit % 8 + width > 8)
        p[bit / 8 + 1] |= static_cast<uint8_t>(v >> 8);
}
int signed_field(unsigned value, unsigned bits) {
    return (value & (1u << (bits - 1))) ? static_cast<int>(value) - (1 << bits)
                                        : static_cast<int>(value);
}
int base_at(const shq_codec_info &info, const uint8_t *packed, size_t index) {
    const auto *block = packed + (index / info.block_elements) * info.block_bytes;
    return signed_field(read_field(block, index % info.block_elements, info.base_bits),
                        info.base_bits);
}
int group_at(const shq_codec_info &info, const uint8_t *packed, size_t index) {
    if (!info.group_bits)
        return 0;
    const size_t per_block = info.block_elements / info.group_size;
    const auto *block =
        packed + (index / per_block) * info.block_bytes + info.block_elements * info.base_bits / 8;
    const unsigned code = read_field(block, index % per_block, info.group_bits);
    return info.group_signed ? signed_field(code, info.group_bits) : static_cast<int>(code);
}
bool valid_padding(const shq_codec_info &c, const uint8_t *data, size_t bytes) {
    unsigned used = (c.block_elements / c.group_size * c.group_bits) % 8;
    if (!used)
        return true;
    unsigned mask = 0xffu << used;
    for (size_t at = c.block_bytes - 1; at < bytes; at += c.block_bytes)
        if (data[at] & mask)
            return false;
    return true;
}
int operand_at(const shq_codec_info &info, const uint8_t *packed, size_t index) {
    const int q = base_at(info, packed, index);
    const int r = group_at(info, packed, index / info.group_size);
    int value;
    if (info.shift_bits) {
        const int append = r & ((1 << info.append_bits) - 1);
        value = (q * (1 << info.append_bits) + append) * (1 << (r >> info.append_bits));
    } else
        value = q * (1 << info.append_bits) + r;
    const int divisor = 1 << info.drop_lsb_bits;
    value = value >= 0 ? value / divisor : -((-value + divisor - 1) / divisor);
    return info.saturate ? std::max(info.clamp_min, std::min(info.clamp_max, value)) : value;
}
float bf16(uint16_t v) {
    static_assert(sizeof(float) == sizeof(uint32_t) && std::numeric_limits<float>::is_iec559,
                  "Requires IEEE 754 binary32");
    const uint32_t bits = static_cast<uint32_t>(v) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}
bool valid_signs(const uint16_t *signs, size_t count) {
    for (size_t i = 0; i < count; ++i)
        if (signs[i] != 0x3f80 && signs[i] != 0xbf80)
            return false;
    return true;
}
shq_status transform(float *values, size_t rows, size_t columns, const uint16_t *signs,
                     shq_direction direction) {
    constexpr float norm = 0.04419417382415922f;
    for (size_t row = 0; row < rows; ++row) {
        for (size_t block = 0; block < columns; block += 512) {
            float *v = values + row * columns + block;
            if (direction == SHQ_FORWARD)
                for (size_t i = 0; i < 512; ++i)
                    v[i] *= bf16(signs[block + i]);
            for (size_t stride = 1; stride < 512; stride *= 2) {
                for (size_t begin = 0; begin < 512; begin += 2 * stride) {
                    for (size_t i = 0; i < stride; ++i) {
                        const float a = v[begin + i], b = v[begin + stride + i];
                        v[begin + i] = a + b;
                        v[begin + stride + i] = a - b;
                    }
                }
            }
            for (size_t i = 0; i < 512; ++i) {
                v[i] *= norm;
                if (direction == SHQ_INVERSE)
                    v[i] *= bf16(signs[block + i]);
                if (!std::isfinite(v[i]))
                    return SHQ_NONFINITE;
            }
        }
    }
    return SHQ_OK;
}
} // namespace

extern "C" {
const char *shq_version(void) { return SHQ_VERSION; }
uint32_t shq_abi_version(void) { return SHQ_ABI_VERSION; }
shq_status shq_make_codec(const shq_format *input, shq_codec *output) {
    if (!input || !output)
        return SHQ_INVALID_ARGUMENT;
    shq_format f = *input;
    shq_codec_info value{};
    if (!resolve_format(f, value))
        return SHQ_INVALID_ARGUMENT;
    for (size_t i = 0; i < sizeof(codecs) / sizeof(codecs[0]); ++i) {
        const auto &c = codecs[i];
        if (c.base_bits == f.base_bits && c.group_size == f.group_size &&
            c.append_bits == f.append_bits && c.shift_bits == f.shift_bits &&
            c.group_signed == f.group_signed && c.drop_lsb_bits == f.drop_lsb_bits &&
            c.saturate == f.saturate && c.clamp_min == f.clamp_min && c.clamp_max == f.clamp_max) {
            *output = i + 1;
            return SHQ_OK;
        }
    }
    *output = encode_format(f);
    return SHQ_OK;
}
shq_status shq_get_format(shq_codec codec, shq_format *output) {
    if (!output || output->struct_size != sizeof(*output))
        return SHQ_INVALID_ARGUMENT;
    auto *c = lookup(codec);
    if (!c)
        return SHQ_UNSUPPORTED;
    *output = {sizeof(*output), c->base_bits,     c->group_size, c->append_bits, c->shift_bits,
               c->group_signed, c->drop_lsb_bits, c->saturate,   c->clamp_min,   c->clamp_max};
    return SHQ_OK;
}

const char *shq_status_string(shq_status s) {
    switch (s) {
    case SHQ_OK:
        return "success";
    case SHQ_INVALID_ARGUMENT:
        return "invalid argument";
    case SHQ_UNSUPPORTED:
        return "unsupported codec or operation";
    case SHQ_BUFFER_TOO_SMALL:
        return "output buffer too small";
    case SHQ_OUT_OF_RANGE:
        return "code outside declared range";
    case SHQ_SIZE_OVERFLOW:
        return "size arithmetic overflow";
    case SHQ_NONFINITE:
        return "non-finite input or result";
    case SHQ_OUT_OF_MEMORY:
        return "allocation failed";
    default:
        return "unknown status";
    }
}
shq_status shq_get_codec_info(shq_codec codec, shq_codec_info *info) {
    if (!info || info->struct_size != sizeof(*info))
        return SHQ_INVALID_ARGUMENT;
    const auto *found = lookup(codec);
    if (!found)
        return SHQ_UNSUPPORTED;
    *info = *found;
    return SHQ_OK;
}
shq_status shq_packed_size(shq_codec codec, size_t rows, size_t columns, size_t *bytes) {
    if (!bytes)
        return SHQ_INVALID_ARGUMENT;
    size_t count = 0, result = 0;
    const auto s = geometry(lookup(codec), rows, columns, count, result);
    if (s == SHQ_OK)
        *bytes = result;
    return s;
}
shq_status shq_pack(shq_codec codec, size_t rows, size_t columns, const int8_t *base,
                    size_t base_count, const int8_t *groups, size_t group_count, uint8_t *packed,
                    size_t packed_bytes) {
    const auto *info = lookup(codec);
    size_t count = 0, bytes = 0;
    const auto s = geometry(info, rows, columns, count, bytes);
    if (s != SHQ_OK)
        return s;
    if (!base || (info->group_bits && !groups) || !packed || base_count != count ||
        group_count != (info->group_bits ? count / info->group_size : 0))
        return SHQ_INVALID_ARGUMENT;
    if (packed_bytes < bytes)
        return SHQ_BUFFER_TOO_SMALL;
    if (overlap(base, count, packed, bytes) ||
        overlap(groups, (info->group_bits ? count / info->group_size : 0), packed, bytes))
        return SHQ_INVALID_ARGUMENT;
    const int qmin = -(1 << (info->base_bits - 1)), qmax = -qmin - 1;
    const int rmin = info->group_signed ? -(1 << (info->group_bits - 1)) : 0;
    const int rmax = info->group_signed ? -rmin - 1 : (1 << info->group_bits) - 1;
    for (size_t i = 0; i < count; ++i)
        if (base[i] < qmin || base[i] > qmax)
            return SHQ_OUT_OF_RANGE;
    for (size_t i = 0; i < (info->group_bits ? count / info->group_size : 0); ++i)
        if (groups[i] < rmin || groups[i] > rmax)
            return SHQ_OUT_OF_RANGE;
    std::memset(packed, 0, bytes);
    for (size_t i = 0; i < count; ++i)
        write_field(packed + i / info->block_elements * info->block_bytes, i % info->block_elements,
                    info->base_bits, static_cast<unsigned>(base[i]));
    for (size_t i = 0; i < (info->group_bits ? count / info->group_size : 0); ++i)
        write_field(packed + i / (info->block_elements / info->group_size) * info->block_bytes +
                        info->block_elements * info->base_bits / 8,
                    i % (info->block_elements / info->group_size), info->group_bits,
                    static_cast<unsigned>(groups[i]));
    return SHQ_OK;
}
shq_status shq_unpack(shq_codec codec, size_t rows, size_t columns, const uint8_t *packed,
                      size_t packed_bytes, int8_t *base, size_t base_count, int8_t *groups,
                      size_t group_count) {
    const auto *info = lookup(codec);
    size_t count = 0, bytes = 0;
    const auto s = geometry(info, rows, columns, count, bytes);
    if (s != SHQ_OK)
        return s;
    if (!packed || !base || (info->group_bits && !groups) || packed_bytes != bytes)
        return SHQ_INVALID_ARGUMENT;
    if (base_count < count || group_count < (info->group_bits ? count / info->group_size : 0))
        return SHQ_BUFFER_TOO_SMALL;
    if (overlap(packed, bytes, base, count) ||
        overlap(packed, bytes, groups, (info->group_bits ? count / info->group_size : 0)) ||
        overlap(base, count, groups, (info->group_bits ? count / info->group_size : 0)))
        return SHQ_INVALID_ARGUMENT;
    if (!valid_padding(*info, packed, bytes))
        return SHQ_INVALID_ARGUMENT;
    for (size_t i = 0; i < count; ++i)
        base[i] = static_cast<int8_t>(base_at(*info, packed, i));
    for (size_t i = 0; i < (info->group_bits ? count / info->group_size : 0); ++i)
        groups[i] = static_cast<int8_t>(group_at(*info, packed, i));
    return SHQ_OK;
}
shq_status shq_decode_i8(shq_codec codec, size_t rows, size_t columns, const uint8_t *packed,
                         size_t packed_bytes, int8_t *output, size_t output_count) {
    const auto *info = lookup(codec);
    size_t count = 0, bytes = 0;
    const auto s = geometry(info, rows, columns, count, bytes);
    if (s != SHQ_OK)
        return s;
    if (!packed || !output || packed_bytes != bytes)
        return SHQ_INVALID_ARGUMENT;
    if (output_count < count)
        return SHQ_BUFFER_TOO_SMALL;
    if (overlap(packed, bytes, output, count))
        return SHQ_INVALID_ARGUMENT;
    if (!valid_padding(*info, packed, bytes))
        return SHQ_INVALID_ARGUMENT;
    for (size_t i = 0; i < count; ++i)
        output[i] = static_cast<int8_t>(operand_at(*info, packed, i));
    return SHQ_OK;
}
shq_status shq_h512_f32(size_t rows, size_t columns, const float *input, size_t input_count,
                        const uint16_t *signs, size_t signs_count, float *output,
                        size_t output_count, shq_direction direction) {
    size_t count = 0, bytes = 0, sign_bytes = 0;
    if (!rows || !columns || columns % 512)
        return SHQ_INVALID_ARGUMENT;
    if (!mul(rows, columns, count) || !mul(count, sizeof(float), bytes) ||
        !mul(columns, sizeof(uint16_t), sign_bytes))
        return SHQ_SIZE_OVERFLOW;
    if (!input || !output || !signs || input_count != count || signs_count != columns ||
        (direction != SHQ_FORWARD && direction != SHQ_INVERSE))
        return SHQ_INVALID_ARGUMENT;
    if (output_count < count)
        return SHQ_BUFFER_TOO_SMALL;
    if ((input != output && overlap(input, bytes, output, bytes)) ||
        overlap(signs, sign_bytes, output, bytes))
        return SHQ_INVALID_ARGUMENT;
    if (!valid_signs(signs, columns))
        return SHQ_INVALID_ARGUMENT;
    for (size_t i = 0; i < count; ++i)
        if (!std::isfinite(input[i]))
            return SHQ_NONFINITE;
    try {
        std::vector<float> scratch(input, input + count);
        const auto status = transform(scratch.data(), rows, columns, signs, direction);
        if (status != SHQ_OK)
            return status;
        std::memcpy(output, scratch.data(), bytes);
        return SHQ_OK;
    } catch (const std::bad_alloc &) {
        return SHQ_OUT_OF_MEMORY;
    } catch (...) {
        return SHQ_SIZE_OVERFLOW;
    }
}
shq_status shq_validate_matrix(const shq_matrix_view *m) {
    if (!m || m->struct_size != sizeof(*m))
        return SHQ_INVALID_ARGUMENT;
    const auto *info = lookup(m->codec);
    size_t count = 0, bytes = 0, inputs = 0, outbytes = 0;
    auto status = geometry(info, m->rows, m->columns, count, bytes);
    if (status != SHQ_OK)
        return status;
    if (!mul(m->scale_in_rows, m->columns, inputs) || !mul(count, sizeof(float), outbytes))
        return SHQ_SIZE_OVERFLOW;
    if (!m->data || m->data_bytes != bytes || !m->scale_out || !m->scale_in || !m->segments ||
        !m->scale_in_rows || !m->segment_count || m->segment_count > m->rows ||
        m->scale_out_count != m->rows || m->scale_in_count != inputs)
        return SHQ_INVALID_ARGUMENT;
    size_t companion_bytes = 0;
    if (!mul(inputs, sizeof(uint16_t), companion_bytes) ||
        !mul(m->rows, sizeof(uint16_t), companion_bytes) ||
        !mul(m->columns, sizeof(uint16_t), companion_bytes) ||
        !mul(m->segment_count, sizeof(shq_scale_segment), companion_bytes))
        return SHQ_SIZE_OVERFLOW;
    bool rotated = m->signs != nullptr;
    if (rotated ? (m->signs_count != m->columns || m->columns % 512) : m->signs_count != 0)
        return SHQ_INVALID_ARGUMENT;
    if (!valid_padding(*info, m->data, bytes) || (rotated && !valid_signs(m->signs, m->columns)))
        return SHQ_INVALID_ARGUMENT;
    size_t end = 0;
    for (size_t i = 0; i < m->segment_count; ++i) {
        const auto &seg = m->segments[i];
        if (seg.row_begin != end || seg.row_end <= end || seg.row_end > m->rows ||
            seg.scale_index >= m->scale_in_rows)
            return SHQ_INVALID_ARGUMENT;
        end = seg.row_end;
    }
    if (end != m->rows)
        return SHQ_INVALID_ARGUMENT;
    try {
        std::vector<float> maxima(m->scale_in_rows, 0);
        for (size_t i = 0; i < inputs; ++i) {
            float f = bf16(m->scale_in[i]);
            if (!std::isfinite(f))
                return SHQ_NONFINITE;
            maxima[i / m->columns] = std::max(maxima[i / m->columns], std::abs(f));
        }
        for (size_t row = 0; row < m->rows; ++row)
            if (!std::isfinite(bf16(m->scale_out[row])))
                return SHQ_NONFINITE;
        // All codes are legal under a validated descriptor. A conservative
        // arithmetic bound proves the usual case without decoding every code.
        // H512 butterflies precede normalization, hence the extra headroom.
        double limit = double(std::numeric_limits<float>::max()) / (rotated ? 1024 : 2);
        std::vector<float> row_output;
        for (size_t i = 0; i < m->segment_count; ++i) {
            const auto &seg = m->segments[i];
            for (size_t row = seg.row_begin; row < seg.row_end; ++row) {
                double co = std::abs(double(bf16(m->scale_out[row])));
                if (co * 128 <= limit && co * 128 * double(maxima[seg.scale_index]) <= limit)
                    continue;
                // Extreme scales get an exact bounded-memory reference check;
                // do not reject valid all-zero codes on a worst-case bound.
                if (row_output.empty())
                    row_output.resize(m->columns);
                shq_matrix_view one = *m;
                shq_scale_segment domain{0, 1, 0};
                one.rows = 1;
                one.data = m->data + row * (bytes / m->rows);
                one.data_bytes = bytes / m->rows;
                one.scale_out = m->scale_out + row;
                one.scale_out_count = 1;
                one.scale_in = m->scale_in + seg.scale_index * m->columns;
                one.scale_in_rows = 1;
                one.scale_in_count = m->columns;
                one.segments = &domain;
                one.segment_count = 1;
                status = shq_dequantize_f32(&one, row_output.data(), row_output.size());
                if (status != SHQ_OK)
                    return status;
            }
        }
        return SHQ_OK;
    } catch (const std::bad_alloc &) {
        return SHQ_OUT_OF_MEMORY;
    } catch (...) {
        return SHQ_SIZE_OVERFLOW;
    }
}
shq_status shq_dequantize_f32(const shq_matrix_view *m, float *output, size_t output_count) {
    if (!m || m->struct_size != sizeof(*m))
        return SHQ_INVALID_ARGUMENT;
    const auto *info = lookup(m->codec);
    size_t count = 0, bytes = 0, out_bytes = 0, input_count = 0, input_bytes = 0;
    const auto s = geometry(info, m->rows, m->columns, count, bytes);
    if (s != SHQ_OK)
        return s;
    size_t scale_out_bytes = 0, sign_bytes = 0, segment_bytes = 0;
    if (!mul(count, sizeof(float), out_bytes) || !mul(m->scale_in_rows, m->columns, input_count) ||
        !mul(input_count, sizeof(uint16_t), input_bytes) ||
        !mul(m->rows, sizeof(uint16_t), scale_out_bytes) ||
        !mul(m->columns, sizeof(uint16_t), sign_bytes) ||
        !mul(m->segment_count, sizeof(shq_scale_segment), segment_bytes))
        return SHQ_SIZE_OVERFLOW;
    if (!output || !m->data || m->data_bytes != bytes || !m->scale_out || !m->scale_in ||
        !m->segments || !m->scale_in_rows || !m->segment_count || m->segment_count > m->rows ||
        m->scale_out_count != m->rows || m->scale_in_count != input_count)
        return SHQ_INVALID_ARGUMENT;
    if (output_count < count)
        return SHQ_BUFFER_TOO_SMALL;
    if (!valid_padding(*info, m->data, bytes))
        return SHQ_INVALID_ARGUMENT;
    const bool rotated = m->signs != nullptr;
    if (rotated ? (m->signs_count != m->columns || m->columns % 512 != 0) : m->signs_count != 0)
        return SHQ_INVALID_ARGUMENT;
    if (overlap(output, out_bytes, m, sizeof(*m)) || overlap(output, out_bytes, m->data, bytes) ||
        overlap(output, out_bytes, m->scale_out, scale_out_bytes) ||
        overlap(output, out_bytes, m->scale_in, input_bytes) ||
        overlap(output, out_bytes, m->segments, segment_bytes) ||
        (rotated && overlap(output, out_bytes, m->signs, sign_bytes)))
        return SHQ_INVALID_ARGUMENT;
    size_t end = 0;
    for (size_t i = 0; i < m->segment_count; ++i) {
        const auto &seg = m->segments[i];
        if (seg.row_begin != end || seg.row_end <= end || seg.row_end > m->rows ||
            seg.scale_index >= m->scale_in_rows)
            return SHQ_INVALID_ARGUMENT;
        end = seg.row_end;
    }
    if (end != m->rows || (rotated && !valid_signs(m->signs, m->columns)))
        return SHQ_INVALID_ARGUMENT;
    for (size_t i = 0; i < m->rows; ++i)
        if (!std::isfinite(bf16(m->scale_out[i])))
            return SHQ_NONFINITE;
    for (size_t i = 0; i < input_count; ++i)
        if (!std::isfinite(bf16(m->scale_in[i])))
            return SHQ_NONFINITE;
    try {
        std::vector<float> scratch(count);
        for (size_t segment = 0; segment < m->segment_count; ++segment) {
            const auto &seg = m->segments[segment];
            for (size_t row = seg.row_begin; row < seg.row_end; ++row) {
                for (size_t col = 0; col < m->columns; ++col) {
                    const size_t i = row * m->columns + col;
                    float value = static_cast<float>(operand_at(*info, m->data, i));
                    value *= bf16(m->scale_out[row]);
                    value *= bf16(m->scale_in[seg.scale_index * m->columns + col]);
                    if (!std::isfinite(value))
                        return SHQ_NONFINITE;
                    scratch[i] = value;
                }
            }
        }
        if (rotated) {
            const auto status =
                transform(scratch.data(), m->rows, m->columns, m->signs, SHQ_INVERSE);
            if (status != SHQ_OK)
                return status;
        }
        std::memcpy(output, scratch.data(), out_bytes);
        return SHQ_OK;
    } catch (const std::bad_alloc &) {
        return SHQ_OUT_OF_MEMORY;
    } catch (...) {
        return SHQ_SIZE_OVERFLOW;
    }
}
} // extern "C"
