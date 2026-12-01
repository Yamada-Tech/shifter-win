"""Print GGUF metadata keys (and the chat template) without loading tensors."""

import struct
import sys

# GGUF v3 type ids: 0 u8, 1 i8, 2 u16, 3 i16, 4 u32, 5 i32, 6 f32, 7 bool,
# 8 string, 9 array, 10 u64, 11 i64, 12 f64.
SCALARS = {
    0: ("B", 1), 1: ("b", 1), 2: ("H", 2), 3: ("h", 2), 4: ("I", 4), 5: ("i", 4),
    6: ("F", 4), 7: ("?", 1), 10: ("Q", 8), 11: ("q", 8), 12: ("d", 8),
}


def string(read):
    size = struct.unpack("<Q", read(8))[0]
    return read(size).decode("utf-8", "replace")


def value(kind, read):
    if kind == 8:                                   # string
        return string(read)
    if kind == 9:                                   # array: element type then count
        element = struct.unpack("<I", read(4))[0]
        count = struct.unpack("<Q", read(8))[0]
        rows = [value(element, read) for _ in range(count)]
        if len(rows) > 12 and all(isinstance(row, int) for row in rows):
            return f"<array[{element}] {count} items: {rows[:12]}...>"
        return rows
    format, size = SCALARS[kind]
    return struct.unpack(format, read(size))[0]


def main():
    path = sys.argv[1]
    filters = sys.argv[2:]
    with open(path, "rb") as handle:
        read = handle.read
        if read(4) != b"GGUF":
            raise SystemExit("not a GGUF file")
        version = struct.unpack("<I", read(4))[0]
        tensors = struct.unpack("<Q", read(8))[0]
        pairs = struct.unpack("<Q", read(8))[0]
        print(f"version {version}  tensors {tensors}  metadata pairs {pairs}")
        for _ in range(pairs):
            name = string(read)
            kind = struct.unpack("<I", read(4))[0]
            data = value(kind, read)
            if filters and not any(key in name for key in filters):
                print(f"  key: {name} (type {kind})")
                continue
            text = data if isinstance(data, str) else repr(data)
            print(f"--- {name} (type {kind}, {len(text)} chars) ---")
            print(text)


if __name__ == "__main__":
    main()
