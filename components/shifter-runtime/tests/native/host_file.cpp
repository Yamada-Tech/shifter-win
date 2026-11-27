#include "shifter/native/host/file.h"

#include <array>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <system_error>

int main(int argc, char** argv) {
    using namespace shifter_native::io;
    if (argc != 2) return 1;
    const auto path = std::filesystem::path(argv[1]);
    try {
        {
            std::ofstream output(path, std::ios::binary);
            output.exceptions(std::ios::failbit | std::ios::badbit);
            output << "portable file reads";
        }
        {
            ReadOnlyFile source(path);
            std::array<std::byte, 4> bytes{};
            const auto text = [&] {
                return std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size());
            };
            source.read_exact(9, bytes);
            if (text() != "file") throw std::runtime_error("positioned read returned wrong bytes");
            const auto window = read_window_for(source.view(), source.bytes() - 1, 1);
            if (window.bytes != 1 || window.prefix != 0 || window.required != 1 ||
                source.read_window(window.offset, bytes) != 1 ||
                bytes[0] != static_cast<std::byte>('s')) {
                throw std::runtime_error("incorrect buffered EOF window");
            }
            bool rejected = false;
            try {
                source.read_exact(source.bytes() - 1, bytes);
            } catch (const std::system_error&) {
                rejected = true;
            }
            if (!rejected) throw std::runtime_error("exact read accepted truncated input");
        }
        std::filesystem::remove(path);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
