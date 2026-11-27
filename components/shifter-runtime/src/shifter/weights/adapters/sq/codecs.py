"""Canonical SQ blocks: 32 signed base codes followed by four 2-bit states.

Native code/state planes are byte streams, never GPU swizzles. No floating-point
conversion is performed: scale and sign words stay exact BF16 bit patterns.
"""
import numpy as np

def pack_sq(q,states,bits):
    if bits not in (4,5,6):raise ValueError('unsupported SQ width')
    q=np.frombuffer(q,np.uint8).reshape(-1,4*bits)
    r=np.frombuffer(states,np.uint8).reshape(-1,1)
    if len(q)!=len(r):raise ValueError('base/state extent mismatch')
    return np.concatenate((q,r),axis=1).tobytes()

def unpack_sq(core, bits):
    if bits not in (4, 5, 6):
        raise ValueError('unsupported SQ width')
    # Copy each block of codes as an opaque record. A strided byte matrix
    # forces NumPy to copy individual bytes and allocate two intermediate arrays.
    block = np.dtype([('codes', f'V{4 * bits}'), ('state', np.uint8)])
    records = np.frombuffer(core, dtype=block)
    return records['codes'].tobytes(), records['state'].tobytes()

def pack_grouped(raw, geometry, spec, shape):
    """Repack row-split byte planes as interleaved logical groups."""
    n, k = shape
    if k % spec.group_size:
        raise ValueError('partial auxiliary group')
    data = memoryview(raw).cast('B')
    if data.nbytes != geometry.payload_bytes:
        raise ValueError(f'row-split payload has {data.nbytes} bytes, expected {geometry.payload_bytes}')

    count = k // spec.group_size

    def groups(offset, plane_bytes, bytes_per_group):
        plane = data[offset:offset + plane_bytes]
        return np.frombuffer(plane, dtype=np.uint8).reshape(n, geometry.groups_per_row, bytes_per_group)[:, :count]

    scales = groups(geometry.scale_offset, geometry.scale_bytes, 2)
    base = groups(geometry.base_offset, geometry.base_bytes, geometry.base_bytes_per_group)
    pieces = [scales, base]
    if geometry.high_bytes_per_group:
        pieces.append(groups(geometry.high_offset, geometry.high_bytes, geometry.high_bytes_per_group))
    return np.concatenate(pieces, axis=2).tobytes()
