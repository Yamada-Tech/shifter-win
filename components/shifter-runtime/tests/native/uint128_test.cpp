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
    // Pattern coverage for the 4-file replacement (must compile and be correct).
    {
        // static_cast<uint128_t>(0) and ~ (constexpr)
        constexpr uint128_t maximum = ~uint128_t(0);
        check(maximum.hi == 0xFFFFFFFFFFFFFFFFULL && maximum.lo == 0xFFFFFFFFFFFFFFFFULL, "const_max", kCaseCount);

        // static_cast<std::uint64_t>(128->64 explicit conversion)
        uint128_t v(0xDEADULL, 0xBEEFULL);
        check(static_cast<std::uint64_t>(v) == 0xBEEFULL, "explicit_u64_cast", kCaseCount);

        // u128 > std::numeric_limits<std::uint64_t>::max()
        uint128_t big(1ULL, 0ULL);
        check(big > std::numeric_limits<std::uint64_t>::max(), "u128_gt_u64max", kCaseCount);

        // suffix * (suffix + 1U) / 2U (u128 / unsigned)
        uint128_t suffix(0x123456789ULL);
        uint128_t triangular = suffix * (suffix + 1U) / 2U;
        // Python-computed: 0x123456789 * (0x123456789 + 1) / 2 = 0xa5b36e19c97f776d (hi=0)
        check(triangular.hi == 0ULL && triangular.lo == 0xa5b36e19c97f776dULL, "suffix_triangular", kCaseCount);

        // 2 * peak <= 3 * minimum (left side is int literal)
        uint128_t peak(1ULL, 0ULL), minimum(1ULL, 2ULL);
        check(2 * peak <= 3 * minimum, "int_mul_compare", kCaseCount);

        // (product + kContextCostQ32One - 1U) >> 32U
        constexpr std::uint64_t kOne = 1ULL << 32U;
        uint128_t product(1ULL, 0xFFFFFFFFFFFFFFFFULL);
        auto q32 = (product + kOne - 1U) >> 32U;
        // Python-computed: (product + (1<<32) - 1) >> 32 = 0x200000000
        check(q32.hi == 0ULL && q32.lo == 0x200000000ULL, "q32_shift", kCaseCount);

        // usable * request_count * tokens_per_request / device_bytes
        uint128_t usable(1ULL, 0x1234ULL);
        std::uint32_t request_count = 7u;
        std::uint32_t tokens_per_request = 11u;
        std::uint64_t device_bytes = 1ULL << 32U;
        auto est = usable * request_count * tokens_per_request / device_bytes;
        // Python-computed: ((2^64 + 0x1234) * 7 * 11) / 2^32 = 0x4d00000000
        check(est.hi == 0ULL && est.lo == 0x4d00000000ULL, "capacity_chain", kCaseCount);
    }
    if (failures == 0) {
        std::printf("ALL %zu cases passed\n", kCaseCount);
        return 0;
    }
    std::printf("%d failures\n", failures);
    return 1;
}
