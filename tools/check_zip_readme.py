"""Verify the README-win.txt inside the release zip carries the current text."""

import sys
import zipfile

archive = zipfile.ZipFile(sys.argv[1])
name = next(row for row in archive.namelist()
            if row.replace("\\", "/").endswith("README-win.txt"))
text = archive.read(name).decode("utf-8")
needle = sys.argv[2] if len(sys.argv) > 2 else r".\shifter.exe"
print(name)
print(f"lines: {len(text.splitlines())}  occurrences of {needle!r}: {text.count(needle)}")
for index, line in enumerate(text.splitlines(), 1):
    if needle in line:
        print(f"  {index}: {line}")
