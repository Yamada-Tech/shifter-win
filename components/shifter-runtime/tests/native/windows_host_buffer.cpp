// CPU only. Compile with buffer.cpp, the runtime src and CUDA include directories.
#include <shifter/recipes/types/cuda/native/core/buffer.h>
#include <shifter/recipes/types/cuda/native/core/device.h>
#include <cassert>
#include <cstdlib>
#include <limits>
#include <utility>
#include <windows.h>

namespace shifter_native {
DeviceMemorySnapshot device_memory_snapshot(Device) { std::abort(); }
void DeviceReservation::grow(std::size_t) { std::abort(); }
}

int main() {
    using namespace shifter_native;
    SYSTEM_INFO info{};
    GetSystemInfo(&info);
    const std::size_t page = info.dwPageSize;
    constexpr std::size_t table = 2u << 20;
    auto budget = std::make_shared<AllocationBudget>();
    budget->host_limit = table + 2 * page;
    AllocationBudgetScope scope(budget);
    {
        HostBuffer empty(0);
        assert(!empty.data());
        HostBuffer a(table + 1, 256, HostBuffer::Use::Table);
        auto* address = static_cast<unsigned char*>(a.data());
        assert(reinterpret_cast<std::uintptr_t>(address) % page == 0);
        address[table] = 42;
        a.seal();
        assert(!a.sealed());
        HostBuffer b(1);
        assert(host_available() == 0);
        try { HostBuffer excess(1); assert(false); } catch (const HostAllocationError&) {}
        b = std::move(a);
        HostBuffer c(std::move(b));
        assert(!a.data() && !b.data() && c.data() == address && address[table] == 42);
        assert(host_available() == page);
    }
    assert(budget->host_used == 0);
    HostBuffer aligned(1, 131072);
    assert(reinterpret_cast<std::uintptr_t>(aligned.data()) % 131072 == 0);
    try { HostBuffer overflow((std::numeric_limits<std::size_t>::max)()); assert(false); }
    catch (const std::bad_alloc&) {}
}
