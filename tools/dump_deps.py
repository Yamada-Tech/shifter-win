"""Print the DLLs imported by each shipped binary (import table, not just dependents)."""

import re
import subprocess
import sys

DUMPBIN = (r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools"
           r"\MSVC\14.44.35207\bin\Hostx64\x64\dumpbin.exe")


def imported(path):
    text = subprocess.run([DUMPBIN, "/imports", path], capture_output=True,
                          text=True, errors="replace").stdout
    return sorted(set(match.group(1) for match in
                      re.finditer(r"^\s{2,}([A-Za-z0-9_.-]+\.dll)\s*:?", text, re.M)))


def main():
    for path in sys.argv[1:]:
        print(path.rsplit("\\", 1)[-1])
        for dll in imported(path):
            print("   ", dll)


if __name__ == "__main__":
    main()
