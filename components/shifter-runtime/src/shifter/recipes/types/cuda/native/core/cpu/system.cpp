#include "shifter/recipes/types/cuda/native/core/cpu/system.h"

#include <condition_variable>
#include <memory>
#include <mutex>
#include <stdexcept>

namespace shifter_native {

std::vector<std::thread> cpu_detail::start_workers(std::uint32_t count,
                                                   WorkerBody body, void* argument) {
    if (count == 0 || !body)
        throw std::invalid_argument("invalid CPU worker startup");

    struct Startup {
        std::mutex mutex;
        std::condition_variable changed;
        enum class Decision { Pending, Run, Cancel } decision = Decision::Pending;
    };

    auto startup = std::make_shared<Startup>();
    std::vector<std::thread> threads;
    threads.reserve(count);
    try {
        for (std::uint32_t rank = 0; rank < count; ++rank) {
            threads.emplace_back([startup, body, argument, rank]() mutable {
                bool run;
                {
                    std::unique_lock lock(startup->mutex);
                    startup->changed.wait(
                        lock, [&] { return startup->decision != Startup::Decision::Pending; });
                    run = startup->decision == Startup::Decision::Run;
                }
                startup.reset();
                if (run) body(argument, rank);
            });
        }
        {
            std::unique_lock lock(startup->mutex);
            startup->decision = Startup::Decision::Run;
        }
        startup->changed.notify_all();
    } catch (...) {
        {
            std::lock_guard lock(startup->mutex);
            startup->decision = Startup::Decision::Cancel;
        }
        startup->changed.notify_all();
        join_workers(threads);
        throw;
    }
    return threads;
}

void cpu_detail::join_workers(std::span<std::thread> workers) noexcept {
    for (auto& worker : workers)
        if (worker.joinable()) worker.join();
}

} // namespace shifter_native
