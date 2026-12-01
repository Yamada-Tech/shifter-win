// Shifter Windows launcher: start the bundled Python engine relative to this exe.
// Nothing is looked up on PATH, so the unpacked folder is self-contained.
#include <windows.h>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <process.h>
#include <string>
#include <vector>

int wmain(int argc, wchar_t **argv) {
    wchar_t own[MAX_PATH];
    if (GetModuleFileNameW(nullptr, own, MAX_PATH) == 0) {
        std::fwprintf(stderr, L"shifter: cannot locate shifter.exe\n");
        return 2;
    }
    std::wstring directory(own);
    const std::wstring::size_type slash = directory.find_last_of(L"\\/");
    directory = (slash == std::wstring::npos) ? std::wstring(L".") : directory.substr(0, slash);
    const std::wstring python = directory + L"\\python\\python.exe";
    if (GetFileAttributesW(python.c_str()) == INVALID_FILE_ATTRIBUTES) {
        std::fwprintf(stderr, L"shifter: missing %s\n", python.c_str());
        return 2;
    }
    std::vector<wchar_t *> arguments;
    arguments.push_back(const_cast<wchar_t *>(python.c_str()));
    arguments.push_back(const_cast<wchar_t *>(L"-m"));
    arguments.push_back(const_cast<wchar_t *>(L"shifter.cli"));
    for (int index = 1; index < argc; ++index) arguments.push_back(argv[index]);
    arguments.push_back(nullptr);
    _wexecv(python.c_str(), arguments.data());
    std::fwprintf(stderr, L"shifter: cannot start %s (errno %d)\n", python.c_str(), errno);
    return 2;
}
