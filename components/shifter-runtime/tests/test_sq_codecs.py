import pytest

from shifter.weights.adapters.sq.codecs import pack_sq, unpack_sq


@pytest.mark.parametrize('bits', (4, 5, 6))
def test_unpack_sq_preserves_block_order_and_raw_bytes(bits):
    width = 4 * bits
    blocks = [bytes((index * 41 + offset * 23) % 256 for offset in range(width + 1))
              for index in range(19)]
    packed = b''.join(blocks)

    codes, states = unpack_sq(memoryview(packed), bits)

    assert codes == b''.join(block[:-1] for block in blocks)
    assert states == bytes(block[-1] for block in blocks)
    assert pack_sq(codes, states, bits) == packed

    with pytest.raises(ValueError):
        unpack_sq(packed[:-1], bits)
