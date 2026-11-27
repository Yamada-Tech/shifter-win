#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <thread>
#include <vector>

namespace shifter_native {

enum class CpuFeature : std::uint32_t {
    Avx2       = 1U << 0,
    Fma        = 1U << 1,
    F16c       = 1U << 2,
    Avx512F    = 1U << 3,
    Avx512Bw   = 1U << 4,
    Avx512Dq   = 1U << 5,
    Avx512Vl   = 1U << 6,
    Avx512Bf16 = 1U << 7,
    Avx512Vnni = 1U << 8,
    AvxVnni    = 1U << 9,
};

struct CpuFeatures {
    std::uint32_t bits = 0;

    [[nodiscard]] constexpr bool has(CpuFeature feature) const noexcept {
        return (bits & static_cast<std::uint32_t>(feature)) != 0;
    }

    [[nodiscard]] constexpr bool contains(CpuFeatures required) const noexcept {
        return (bits & required.bits) == required.bits;
    }

    [[nodiscard]] constexpr CpuFeatures intersect(CpuFeatures other) const noexcept {
        return {bits & other.bits};
    }
};

struct CpuIdentity {
    std::array<char, 13> vendor{};
    std::uint32_t family = 0, model = 0, stepping = 0;
    bool virtualized = false;
};

[[nodiscard]] CpuIdentity current_cpu_identity() noexcept;
[[nodiscard]] CpuFeatures current_cpu_features() noexcept;

namespace cpu_detail {

struct FeatureRegisters {
    std::uint32_t leaf1_ecx = 0, leaf7_0_ebx = 0, leaf7_0_ecx = 0, leaf7_1_eax = 0;
    std::uint64_t xcr0 = 0;
};

[[nodiscard]] CpuFeatures usable_features(const FeatureRegisters&) noexcept;

// No body starts until every thread is created. Failure joins all started threads.
// The returned threads belong to the caller, which supplies their normal stop/wakeup protocol.
using WorkerBody = void (*)(void*, std::uint32_t) noexcept;
[[nodiscard]] std::vector<std::thread> start_workers(std::uint32_t count,
                                                     WorkerBody body, void* argument);
void join_workers(std::span<std::thread>) noexcept;

} // namespace cpu_detail
} // namespace shifter_native
