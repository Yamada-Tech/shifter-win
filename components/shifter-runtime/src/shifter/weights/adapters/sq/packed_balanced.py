"""Lossless packing of balanced INT8 rows with Shifter Quant SQ descriptors."""


import numpy as np


FEATURE = 'packed-balanced-a8'
FORMATS = {'sq2-g4-a1s1': (4, 1), 'sq2-g8-a3s1': (8, 3)}
BLOCK_ELEMENTS, BLOCK_BYTES = 32, 10

# Native panels use an escape header for the extensions to the original
# two-bit panel tags. The GGUF payload uses the canonical Shifter Quant blocks.
EXTENDED_FORMATS = {
    # name: (header id, base bits, group size, append bits, shift bits, signed)
    'sq3-g4-a1s1': (1, 3, 4, 1, 1, False),
    'sq3-g8-a2s2': (2, 3, 8, 2, 2, False),
    'sq3-g8-a3s1': (3, 3, 8, 3, 1, False),
    'sq4-g4-a1s1': (4, 4, 4, 1, 1, False),
    'shi4-g8-a4s0': (5, 4, 8, 4, 0, True),
    'sq5-g4-a1s1': (6, 5, 4, 1, 1, False),
}
PACKED_ENCODINGS = frozenset(FORMATS) | EXTENDED_FORMATS.keys()


def segment_bytes(segment, columns):
    count = (segment['end'] - segment['begin']) * columns
    encoding = segment['encoding']
    if encoding == 'int8':
        return count
    if encoding in EXTENDED_FORMATS:
        _, bits, group, append, shift, _ = EXTENDED_FORMATS[encoding]
        return count // BLOCK_ELEMENTS * (4 * bits + 4 * (append + shift) // group)
    return count // BLOCK_ELEMENTS * BLOCK_BYTES


def _format(encoding):
    from shifter_quant import Format

    if encoding in EXTENDED_FORMATS:
        _, bits, group, append, shift, signed = EXTENDED_FORMATS[encoding]
        if signed:
            return Format.shi(bits, group, append)
        return Format.sq(bits, group, append, shift)
    group, append = FORMATS[encoding]
    fmt = Format.sq(2, group, append, 1)
    if (fmt.info.block_elements, fmt.info.block_bytes) != (BLOCK_ELEMENTS, BLOCK_BYTES):
        raise RuntimeError('incompatible Shifter Quant SQ block layout')
    return fmt


def _decode(encoding, packed, destination):
    from shifter_quant import _binding

    fmt = _format(encoding)
    data = np.frombuffer(packed, dtype=np.uint8)
    _binding.check(_binding.decode(
        fmt.selector, *destination.shape, _binding.ptr(data), data.size,
        _binding.ptr(destination), destination.size))


def expand(record, data):
    rows, columns = record['shape']
    codes = np.empty((rows, columns), dtype=np.int8)
    offset = 0
    for seg in record['packed_segments']:
        end = offset + segment_bytes(seg, columns)
        out = codes[seg['begin']:seg['end']]
        with memoryview(data)[offset:end] as encoded:
            if seg['encoding'] == 'int8':
                out[:] = np.frombuffer(encoded, np.int8).reshape(out.shape)
            else:
                _decode(seg['encoding'], encoded, out)
        offset = end
    if offset != len(data):
        raise ValueError('incorrect packed balanced core extent')
    return codes


def _pack(encoding, expanded):
    from shifter_quant import _binding

    fmt = _format(encoding)
    group, append = FORMATS[encoding]
    step = 1 << append
    rows, columns = expanded.shape
    values = expanded.reshape(rows, -1, group).astype(np.int16)
    first = values[..., 0]
    same = np.bitwise_or.reduce(values ^ first[..., None], axis=-1)
    low = values.min(axis=-1)
    high = values.max(axis=-1)
    standard = ((same & (step - 1)) == 0) & (low >= -2 * step) & (high < 2 * step)
    shifted = ((same & (2 * step - 1)) == 0) & ((first & 1) == 0) & (low >= -4 * step) & (high < 4 * step)
    if not np.all(standard | shifted):
        raise ValueError('expanded weights contain a group outside the declared SQ format')
    reduced = np.where(standard[..., None], values, values // 2)
    q = (reduced // step).astype(np.int8)
    states = ((reduced[..., 0] & (step - 1)) | ((~standard) * step)).astype(np.int8)
    packed = np.empty(rows * columns // BLOCK_ELEMENTS * BLOCK_BYTES, dtype=np.uint8)
    _binding.check(_binding.pack(
        fmt.selector, rows, columns, _binding.ptr(q), q.size, _binding.ptr(states),
        states.size, _binding.ptr(packed), packed.size))
    control = np.empty_like(expanded)
    _decode(encoding, packed, control)
    if not np.array_equal(control, expanded):
        raise ValueError('packed SQ codes differ from expanded INT8')
    return packed



def pack_fields(encoding, base, states):
    from shifter_quant import _binding

    fmt = _format(encoding)
    base = np.ascontiguousarray(base, dtype=np.int8)
    states = np.ascontiguousarray(states, dtype=np.int8)
    rows, columns = base.shape
    packed = np.empty(base.size // fmt.info.block_elements * fmt.info.block_bytes, dtype=np.uint8)
    _binding.check(_binding.pack(fmt.selector, rows, columns, _binding.ptr(base), base.size,
                                 _binding.ptr(states), states.size, _binding.ptr(packed), packed.size))
    return packed


def unpack_fields(encoding, packed, rows, columns):
    from shifter_quant import _binding

    fmt = _format(encoding)
    packed = np.frombuffer(packed, dtype=np.uint8)
    base = np.empty((rows, columns), dtype=np.int8)
    states = np.empty((rows, columns // fmt.info.group_size), dtype=np.int8)
    _binding.check(_binding.unpack(fmt.selector, rows, columns, _binding.ptr(packed), packed.size,
                                   _binding.ptr(base), base.size, _binding.ptr(states), states.size))
    return base, states


def pack_append_shift(encoding, expanded):
    """Find a canonical exact encoding for already fitted integer weights."""
    _, bits, group, append, shift, signed = EXTENDED_FORMATS[encoding]
    if signed:
        raise ValueError('signed product packing requires the original fields')
    values = expanded.reshape(expanded.shape[0], -1, group).astype(np.int16)
    common = np.bitwise_or.reduce(values ^ values[..., :1], axis=-1)
    low, high = values.min(axis=-1), values.max(axis=-1)
    states = np.full(low.shape, -1, dtype=np.int8)
    for exponent in range(1 << shift):
        scale = 1 << exponent
        span = (1 << (bits - 1 + append)) * scale
        valid = ((common & ((1 << (append + exponent)) - 1)) == 0
                 ) & ((values[..., 0] & (scale - 1)) == 0) & (low >= -span) & (high < span)
        match = (states < 0) & valid
        state = ((values[..., 0] >> exponent) & ((1 << append) - 1)) | (exponent << append)
        states[match] = state[match]
    if np.any(states < 0):
        raise ValueError(f'expanded weights do not fit {encoding}')
    base = (values >> (append + (states >> append))[..., None]).reshape(expanded.shape)
    return pack_fields(encoding, base, states)


def decode(encoding, data, destination):
    _decode(encoding, data, destination)
