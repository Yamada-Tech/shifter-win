"""Report the largest entries of the release zip and the overall compression ratio."""

import sys
import zipfile

archive = zipfile.ZipFile(sys.argv[1])
infos = list(archive.infolist())
packed = sum(info.compress_size for info in infos)
raw = sum(info.file_size for info in infos)
print(f"entries: {len(infos)}  unpacked {raw/1e6:,.1f} MB  packed {packed/1e6:,.1f} MB"
      f"  ({100*packed/raw:.1f}%)")
for info in sorted(infos, key=lambda row: row.file_size, reverse=True)[:14]:
    name = info.filename.replace("\\", "/").rsplit("/", 1)[-1]
    print(f"  {name:<44} {info.file_size/1e6:8.1f} -> {info.compress_size/1e6:8.1f} MB"
          f"  ({100*info.compress_size/info.file_size:.0f}%)")
