/* SPDX-License-Identifier: Apache-2.0 */
#include <shifter_quant/shifter_quant.h>
int main(void) {
    int8_t base[32] = {0}, group[4] = {0}, out[32];
    uint8_t data[18];
    if (shq_pack(SHQ_SHI4_G8_V1, 1, 32, base, 32, group, 4, data, sizeof(data)) != SHQ_OK)
        return 1;
    if (shq_decode_i8(SHQ_SHI4_G8_V1, 1, 32, data, sizeof(data), out, 32) != SHQ_OK)
        return 2;
    for (int i = 0; i < 32; ++i)
        if (out[i] != 0)
            return 3;
    return 0;
}
