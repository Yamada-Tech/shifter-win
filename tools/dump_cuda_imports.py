"""Report which CUDA symbols each shipped binary imports, and from which DLL."""

import re
import subprocess
import sys

DUMPBIN = (r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools"
           r"\MSVC\14.44.35207\bin\Hostx64\x64\dumpbin.exe")


def cuda_imports(path):
    text = subprocess.run([DUMPBIN, "/imports", path], capture_output=True,
                          text=True, errors="replace").stdout
    current = None
    found = {}
    for line in text.splitlines():
        match = re.match(r"^\s{2,}([A-Za-z0-9_.-]+\.dll)\s*:?\s*$", line)
        if match:
            current = match.group(1)
            continue
        if current and re.match(r"^\s+[0-9A-F]{3,4}\s+(cu|cuda)[A-Za-z]", line):
            found.setdefault(current, []).append(line.strip().split()[-1])
    return found


def main():
    for path in sys.argv[1:]:
        print(path.rsplit("\\", 1)[-1])
        found = cuda_imports(path)
        if not found:
            print("    no cu*/cuda* imports (statically linked or none)")
        for dll, symbols in sorted(found.items()):
            print(f"    {dll}: {len(symbols)} symbols, e.g. {symbols[:6]}")


if __name__ == "__main__":
    main()
