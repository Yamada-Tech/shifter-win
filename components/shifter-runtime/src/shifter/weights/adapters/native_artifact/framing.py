"""V3 entry/continuation headers and file payload alignment shared by reader and writer."""

import struct

MAGIC = b"SHIFTR\x00\x01"
PART_MAGIC = b"SHFPRT\x00\x01"
HEADER = struct.Struct("<8sQ16s")
PAYLOAD_ALIGNMENT = 4096
