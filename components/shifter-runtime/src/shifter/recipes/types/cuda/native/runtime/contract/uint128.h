#pragma once

// Portable 128-bit unsigned integer for MSVC. On GCC/Clang this aliases
// unsigned __int128 so identical code compiles on both toolchains. The
// MSVC implementation uses intrinsics and matches unsigned __int128
// semantics: arithmetic is modulo 2^128.
#include <cstdint>
#include <limits>

#if defined(_MSC_VER) && !defined(__clang__)

#include <intrin.h>

namespace shifter_native::runtime {

struct uint128_t {
    std::uint64_t hi = 0;
    std::uint64_t lo = 0;

    constexpr uint128_t() noexcept : hi(0), lo(0) {}
    constexpr uint128_t(std::uint64_t value) noexcept : hi(0), lo(value) {}
    constexpr uint128_t(std::uint64_t h, std::uint64_t l) noexcept : hi(h), lo(l) {}

    constexpr bool operator==(const uint128_t& other) const noexcept {
        return hi == other.hi && lo == other.lo;
    }
    constexpr bool operator!=(const uint128_t& other) const noexcept {
        return !(*this == other);
    }
    constexpr bool operator<(const uint128_t& other) const noexcept {
        return hi < other.hi || (hi == other.hi && lo < other.lo);
    }
    constexpr bool operator<=(const uint128_t& other) const noexcept {
        return *this < other || *this == other;
    }
    constexpr bool operator>(const uint128_t& other) const noexcept { return other < *this; }
    constexpr bool operator>=(const uint128_t& other) const noexcept { return !(*this < other); }
    constexpr bool operator==(std::uint64_t value) const noexcept {
        return hi == 0 && lo == value;
    }
    constexpr bool operator!=(std::uint64_t value) const noexcept {
        return !(*this == value);
    }
    constexpr bool operator<(std::uint64_t value) const noexcept {
        return hi == 0 && lo < value;
    }
    constexpr bool operator<=(std::uint64_t value) const noexcept {
        return hi == 0 && lo <= value;
    }
    constexpr bool operator>(std::uint64_t value) const noexcept {
        return hi != 0 || lo > value;
    }
    constexpr bool operator>=(std::uint64_t value) const noexcept {
        return hi != 0 || lo >= value;
    }

    constexpr uint128_t operator~() const noexcept {
        return uint128_t(~hi, ~lo);
    }

    explicit operator std::uint64_t() const noexcept { return lo; }
};

inline uint128_t from_hi_lo(std::uint64_t h, std::uint64_t l) noexcept {
    return uint128_t(h, l);
}

inline uint128_t operator+(uint128_t a, uint128_t b) noexcept {
    std::uint64_t new_lo = a.lo + b.lo;
    std::uint64_t carry = (new_lo < a.lo) ? 1ULL : 0ULL;
    return uint128_t(a.hi + b.hi + carry, new_lo);
}

inline uint128_t operator-(uint128_t a, uint128_t b) noexcept {
    std::uint64_t new_lo = a.lo - b.lo;
    std::uint64_t borrow = (a.lo < b.lo) ? 1ULL : 0ULL;
    return uint128_t(a.hi - b.hi - borrow, new_lo);
}

// 128-bit multiplication via _umul128.
inline uint128_t operator*(uint128_t a, uint128_t b) noexcept {
    std::uint64_t lo_lo_hi;
    std::uint64_t lo_lo = _umul128(a.lo, b.lo, &lo_lo_hi);

    std::uint64_t mid_hi_hi;
    std::uint64_t mid_hi = _umul128(a.hi, b.lo, &mid_hi_hi);

    std::uint64_t mid_lo_lo;
    std::uint64_t mid_lo = _umul128(a.lo, b.hi, &mid_lo_lo);

    // The product modulo 2^128:
    //   low  64 bits = lo_lo
    //   high 64 bits = (lo_lo_hi + mid_hi + mid_lo) mod 2^64
    // (a.hi*b.hi contributes beyond 2^128, discarded)
    std::uint64_t new_hi = lo_lo_hi + mid_hi + mid_lo;

    return uint128_t(new_hi, lo_lo);
}

inline uint128_t operator*(uint128_t a, std::uint64_t b) noexcept {
    if (b == 0ULL) return uint128_t(0);
    if (a.hi == 0ULL) {
        std::uint64_t hi_part_lo;
        std::uint64_t lo_part = _umul128(a.lo, b, &hi_part_lo);
        return uint128_t(hi_part_lo, lo_part);
    }
    std::uint64_t mid_hi;
    std::uint64_t mid = _umul128(a.hi, b, &mid_hi);
    std::uint64_t lo_hi_part;
    std::uint64_t lo_part = _umul128(a.lo, b, &lo_hi_part);
    // (a.hi * b) contributes mid * 2^64; (a.lo * b) contributes lo_part + lo_hi_part * 2^64.
    // mid_hi beyond 2^128 is discarded.
    return uint128_t(mid + lo_hi_part, lo_part);
}

inline uint128_t operator*(std::uint64_t a, uint128_t b) noexcept { return b * a; }

inline uint128_t operator+(uint128_t a, std::uint64_t b) noexcept {
    std::uint64_t new_lo = a.lo + b;
    std::uint64_t carry = (new_lo < a.lo) ? 1ULL : 0ULL;
    return uint128_t(a.hi + carry, new_lo);
}

inline uint128_t operator+(std::uint64_t a, uint128_t b) noexcept {
    std::uint64_t new_lo = a + b.lo;
    std::uint64_t carry = (new_lo < a) ? 1ULL : 0ULL;
    return uint128_t(b.hi + carry, new_lo);
}

inline uint128_t operator-(uint128_t a, std::uint64_t b) noexcept {
    std::uint64_t new_lo = a.lo - b;
    std::uint64_t borrow = (a.lo < b) ? 1ULL : 0ULL;
    return uint128_t(a.hi - borrow, new_lo);
}

inline uint128_t operator<<(uint128_t a, unsigned int shift) noexcept {
    if (shift == 0U) return a;
    if (shift >= 128U) return uint128_t(0);
    for (unsigned int i = 0; i < shift; ++i) {
        std::uint64_t old_hi = a.hi;
        std::uint64_t old_lo = a.lo;
        std::uint64_t carry = old_lo >> 63U;
        a.lo = (old_lo << 1U);
        a.hi = (old_hi << 1U) | carry;
    }
    return a;
}

inline uint128_t operator>>(uint128_t a, unsigned int shift) noexcept {
    if (shift == 0U) return a;
    if (shift >= 128U) return uint128_t(0);
    for (unsigned int i = 0; i < shift; ++i) {
        std::uint64_t old_hi = a.hi;
        std::uint64_t old_lo = a.lo;
        std::uint64_t new_hi = old_hi >> 1U;
        std::uint64_t new_lo = (old_lo >> 1U) | (old_hi << 63U);
        a.hi = new_hi;
        a.lo = new_lo;
    }
    return a;
}

// Long division by 64-bit divisor. 128-bit dividend / 64-bit divisor.
// Iterate bit by bit from the MSB.
inline uint128_t long_div_u64(uint128_t a, std::uint64_t divisor) noexcept {
    if (divisor == 0ULL) return uint128_t(0);
    uint128_t quotient(0);
    // remainder as a uint128_t
    uint128_t remainder(0);
    for (int i = 127; i >= 0; --i) {
        // shift remainder left by 1 bit
        std::uint64_t new_lo = remainder.lo << 1U;
        std::uint64_t new_hi = (remainder.hi << 1U) | (remainder.lo >> 63U);
        std::uint64_t bit = (i >= 64)
                               ? ((a.hi >> (i - 64)) & 1ULL)
                               : ((a.lo >> i) & 1ULL);
        new_lo |= bit;
        remainder = uint128_t(new_hi, new_lo);

        if (remainder >= uint128_t(0, divisor)) {
            remainder = remainder - uint128_t(0, divisor);
            if (i >= 64) {
                quotient.hi |= (1ULL << (i - 64));
            } else {
                quotient.lo |= (1ULL << i);
            }
        }
    }
    return quotient;
}

inline uint128_t operator/(uint128_t a, std::uint64_t divisor) noexcept {
    return long_div_u64(a, divisor);
}

inline uint64_t to_u64(uint128_t v) noexcept { return v.lo; }

} // namespace shifter_native::runtime

#else // GCC / Clang

namespace shifter_native::runtime {

using uint128_t = unsigned __int128;

inline uint64_t to_u64(uint128_t v) noexcept { return static_cast<uint64_t>(v); }

} // namespace shifter_native::runtime

#endif
