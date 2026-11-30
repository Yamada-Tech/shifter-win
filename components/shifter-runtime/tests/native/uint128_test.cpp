// Standalone CPU test for the portable uint128_t helper.
// Build with MSVC: cl /std:c++20 /EHsc /Icomponents\shifter-runtime\src uint128_test.cpp
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <string>
#include "shifter/recipes/types/cuda/native/runtime/contract/uint128.h"

using namespace shifter_native::runtime;

#include "uint128_expected.cpp"

using namespace uint128_test_expected;

static int failures = 0;

static void check(bool ok, const char* what, std::size_t idx) {
    if (!ok) {
        ++failures;
        std::printf("FAIL idx=%zu %s\n", idx, what);
    }
}

int main() {
    // Extra values: primary shift 32 and shift 1, full 128-bit shifts and comparisons.
    for (std::size_t i = 0; i < kCaseCount; ++i) {
        const auto& c = kCases[i];
        uint128_t a(c.a_hi, c.a_lo);
        uint128_t b(c.b_hi, c.b_lo);

        auto mul = a * b;
        check(mul.hi == c.mul_hi && mul.lo == c.mul_lo, "mul", i);

        auto add = a + b;
        check(add.hi == c.add_hi && add.lo == c.add_lo, "add", i);

        auto sub = a - b;
        check(sub.hi == c.sub_hi && sub.lo == c.sub_lo, "sub", i);

        auto shl = a << 32;
        check(shl.hi == c.shl32_hi && shl.lo == c.shl32_lo, "shl32", i);

        auto shr = a >> 32;
        check(shr.hi == c.shr32_hi && shr.lo == c.shr32_lo, "shr32", i);


        if (c.b_hi == 0ULL && c.b_lo != 0ULL) {
            auto div = a / c.b_lo;
            check(div.hi == c.div_hi && div.lo == c.div_lo, "div", i);
        }

        check((a < b) == c.cmp_lt, "lt", i);
        check((a == b) == c.cmp_eq, "eq", i);
        check((a > b) == c.cmp_gt, "gt", i);
    }
    if (failures == 0) {
        std::printf("ALL %zu cases passed\n", kCaseCount);
        return 0;
    }
    std::printf("%d failures\n", failures);
    return 1;
}
