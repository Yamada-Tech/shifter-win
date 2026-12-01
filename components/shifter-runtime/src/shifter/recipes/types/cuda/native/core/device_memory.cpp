#include "shifter/recipes/types/cuda/native/core/device.h"
#include "shifter/recipes/types/cuda/native/core/platform.h"

#include <algorithm>
#include <fstream>
#include <string>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace shifter_native {
namespace {
void read_system_memory(DeviceMemorySnapshot& snapshot) {
#ifdef _WIN32
    // MemAvailable/MemTotal equivalents: free physical RAM, not commit charge,
    // because the host reservation must stay resident to avoid paging.
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (!GlobalMemoryStatusEx(&status))
        throw std::runtime_error("cannot read system memory availability");
    snapshot.system_available_bytes = static_cast<std::size_t>(status.ullAvailPhys);
    snapshot.system_total_bytes = static_cast<std::size_t>(status.ullTotalPhys);
    if (snapshot.system_available_bytes && snapshot.system_total_bytes) return;
    throw std::runtime_error("cannot read system memory availability");
#else
    std::ifstream input("/proc/meminfo");
    std::string key, rest;
    std::uint64_t kib;
    while (input >> key >> kib) {
        std::getline(input, rest);
        if (key == "MemAvailable:") snapshot.system_available_bytes = kib * 1024;
        if (key == "MemTotal:") snapshot.system_total_bytes = kib * 1024;
        if (snapshot.system_available_bytes && snapshot.system_total_bytes) return;
    }
    throw std::runtime_error("cannot read system memory availability");
#endif
}
} // namespace

DeviceMemorySnapshot device_memory_snapshot(Device device) {
    CudaDeviceScope scope(device);
    DeviceMemorySnapshot snapshot;
    CUDA_CHECK(cudaMemGetInfo(&snapshot.cuda_free_bytes, &snapshot.total_bytes));
    read_system_memory(snapshot);
    snapshot.shared_physical_memory = SHIFTER_NATIVE_SHARED_PHYSICAL_MEMORY != 0;
    return snapshot;
}

std::int64_t device_memory_growth(DeviceMemorySnapshot before, DeviceMemorySnapshot after) {
    return static_cast<std::int64_t>(before.available_bytes()) -
           static_cast<std::int64_t>(after.available_bytes());
}

} // namespace shifter_native
