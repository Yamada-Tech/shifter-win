/* SPDX-License-Identifier: Apache-2.0 */
#include <shifter_quant/shifter_quant.h>
#include <stdio.h>

int main(void) {
    int8_t base[32], groups[4] = {0, 1, 2, 3}, operands[32];
    uint8_t packed[17];
    for (int i = 0; i < 32; ++i)
        base[i] = (int8_t)(i % 16 - 8);
    shq_status status =
        shq_pack(SHQ_SQ4_G8_A1S1_V1, 1, 32, base, 32, groups, 4, packed, sizeof(packed));
    if (status == SHQ_OK)
        status = shq_decode_i8(SHQ_SQ4_G8_A1S1_V1, 1, 32, packed, sizeof(packed), operands, 32);
    if (status != SHQ_OK) {
        fprintf(stderr, "%s\n", shq_status_string(status));
        return 1;
    }
    printf("32 base codes and 4 group states occupy %zu bytes\n", sizeof(packed));
    printf("First decoded operand: %d\n", (int)operands[0]);
    return 0;
}
