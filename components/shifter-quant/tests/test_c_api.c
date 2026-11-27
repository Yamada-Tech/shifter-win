/* SPDX-License-Identifier: Apache-2.0 */
#include <shifter_quant/shifter_quant.h>
#include <stdio.h>
#include <string.h>
int main(void) {
    shq_codec_info info = {0};
    size_t bytes = 0;
    info.struct_size = sizeof(info);
    if (shq_abi_version() != SHQ_ABI_VERSION || strcmp(shq_version(), SHQ_VERSION))
        return 1;
    if (shq_get_codec_info(SHQ_SHI4_G8_V1, &info) != SHQ_OK || info.block_bytes != 18)
        return 2;
    if (shq_packed_size(SHQ_SHI4_G8_V1, 2, 512, &bytes) != SHQ_OK || bytes != 576)
        return 3;
    {
        shq_format f = {0}, restored = {0};
        shq_codec codec = 0;
        f.struct_size = sizeof(f);
        f.base_bits = 3;
        f.group_size = 64;
        f.append_bits = 2;
        f.shift_bits = 2;
        f.drop_lsb_bits = SHQ_AUTO_DROP;
        if (shq_make_codec(&f, &codec) != SHQ_OK)
            return 4;
        restored.struct_size = sizeof(restored);
        if (shq_get_format(codec, &restored) != SHQ_OK || restored.group_size != 64 ||
            restored.drop_lsb_bits != 0)
            return 5;
        if (shq_get_codec_info(codec, &info) != SHQ_OK || info.block_elements != 64 ||
            info.block_bytes != 25)
            return 6;
        f.group_size = 3;
        if (shq_make_codec(&f, &codec) != SHQ_INVALID_ARGUMENT)
            return 7;
    }
    puts("PASS: public header and exported C ABI");
    return 0;
}
