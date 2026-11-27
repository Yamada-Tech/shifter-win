"""Native row-group layout restoration shared by engine model adapters."""
import numpy as np
from shifter.weights.adapters.native_artifact.layouts import row_split_geometry
from shifter.weights.adapters.native_artifact.formats import get_format

def restore_groups(data, fmt, shape):
    g = row_split_geometry(get_format(fmt), shape)
    spec = get_format(fmt)
    bits = spec.bits
    group = spec.group_size
    n, k = shape
    ng = k // group
    b = group * min(bits, 4) // 8 if bits != 8 else group
    h = group * max(0, bits - 4) // 8 if bits != 8 else 0
    core = np.frombuffer(data, np.uint8).reshape(n, ng, 2 + b + h)
    base = np.zeros((n, g.groups_per_row, b), np.uint8)
    scale = np.zeros((n, g.groups_per_row, 2), np.uint8)
    high = np.zeros((n, g.groups_per_row, h), np.uint8)
    scale[:, :ng] = core[:, :, :2]
    base[:, :ng] = core[:, :, 2:2 + b]
    if h:
        high[:, :ng] = core[:, :, 2 + b:]
    result = bytearray(g.payload_bytes)
    result[:g.base_bytes] = base.tobytes()
    result[g.high_offset:g.high_offset + g.high_bytes] = high.tobytes()
    result[g.scale_offset:g.scale_offset + g.scale_bytes] = scale.tobytes()
    return result
