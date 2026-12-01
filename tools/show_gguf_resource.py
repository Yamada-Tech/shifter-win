"""List the GGUF tensor directory of a Shifter GGUF and dump one embedded resource.

Only the header, the metadata and the tensor-info table are read; the resource bytes are
reached by seeking. Nothing is loaded into memory and no GPU work happens.
"""

import struct
import sys


def string(read):
    size = struct.unpack("<Q", read(8))[0]
    return read(size).decode("utf-8", "replace")


def skip_value(kind, read):
    scalars = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if kind == 8:                                   # string
        string(read)
    elif kind == 9:                                 # array
        element = struct.unpack("<I", read(4))[0]
        for _ in range(struct.unpack("<Q", read(8))[0]):
            skip_value(element, read)
    else:
        read(scalars[kind])


def main():
    path = sys.argv[1]
    wanted = sys.argv[2] if len(sys.argv) > 2 else ""
    with open(path, "rb") as handle:
        read = handle.read
        if read(4) != b"GGUF":
            raise SystemExit("not a GGUF file")
        version = struct.unpack("<I", read(4))[0]
        tensors = struct.unpack("<Q", read(8))[0]
        pairs = struct.unpack("<Q", read(8))[0]
        alignment = 32
        for _ in range(pairs):
            key = string(read)
            kind = struct.unpack("<I", read(4))[0]
            if key == "general.alignment":
                alignment = struct.unpack("<I", read(4))[0]
            else:
                skip_value(kind, read)
        entries = []
        for _ in range(tensors):
            name = string(read)
            rank = struct.unpack("<I", read(4))[0]
            dims = [struct.unpack("<Q", read(8))[0] for _ in range(rank)]
            kind = struct.unpack("<I", read(4))[0]
            offset = struct.unpack("<Q", read(8))[0]
            entries.append((name, dims, kind, offset))
        data_start = ((handle.tell() + alignment - 1) // alignment) * alignment
        print(f"version {version} tensors {tensors} alignment {alignment} data_start {data_start}")
        resources = [row for row in entries if "resource" in row[0] or "template" in row[0]]
        for name, dims, kind, offset in resources:
            print(f"  {name}  dims={dims} type={kind} offset={offset}")
        if not wanted:
            return
        for name, dims, kind, offset in resources:
            if wanted not in name:
                continue
            handle.seek(data_start + offset)
            blob = handle.read(dims[0] if dims else 0)
            if len(sys.argv) > 3:                  # exact copy, no re-encoding
                with open(sys.argv[3], "wb") as out:
                    out.write(blob)
                print(f"{name}: wrote {len(blob)} bytes to {sys.argv[3]}")
                return
            print(f"--- {name}: {len(blob)} bytes ---")
            sys.stdout.write(blob.decode("utf-8", "replace"))
            print()


if __name__ == "__main__":
    main()
