#pragma once

#include <filesystem>

namespace shifter_native::host {

[[nodiscard]] void* open_library(const std::filesystem::path& path);
[[nodiscard]] void* library_symbol(void* library, const char* name) noexcept;
void close_library(void* library) noexcept;

} // namespace shifter_native::host
