// SPDX-License-Identifier: Apache-2.0
#include <shifter_quant/shifter_quant.h>
#include <shifter_quant/tensor.hpp>
#include <vector>
int main() {
    size_t bytes = 0;
    if (shq_packed_size(SHQ_SQ6_G8_A1S1_V1, 1, 32, &bytes) != SHQ_OK)
        return 1;
    std::vector<int8_t> base(32, -32), group(4, 2), out(32);
    std::vector<uint8_t> data(bytes);
    if (shq_pack(SHQ_SQ6_G8_A1S1_V1, 1, 32, base.data(), 32, group.data(), 4, data.data(), bytes) !=
        SHQ_OK)
        return 2;
    if (shq_decode_i8(SHQ_SQ6_G8_A1S1_V1, 1, 32, data.data(), bytes, out.data(), 32) != SHQ_OK)
        return 3;
    for (int value : out)
        if (value != -128)
            return 4;
    shq_format f{};
    f.struct_size = sizeof(f);
    f.base_bits = 3;
    f.group_size = 8;
    f.append_bits = 3;
    f.group_signed = 1;
    shq_codec codec;
    shifter_quant::check(shq_make_codec(&f, &codec));
    shifter_quant::Tensor tensor(codec, 1, 32, std::vector<int8_t>(32, -1),
                                 std::vector<int8_t>(4, 1));
    if (tensor.operands() != std::vector<int8_t>(32, -7))
        return 5;
    if (tensor.dequantize() != std::vector<float>(32, -7))
        return 6;
    return 0;
}
