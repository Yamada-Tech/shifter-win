"""Check compact panel preparation and signed products for canonical GGUFs."""

import numpy as np
import pytest

from shifter.weights.adapters.sq.packed_balanced import expand


@pytest.mark.parametrize('k,count,radix', [(2048, 2, 8), (2048, 3, 8), (2048, 3, 16), (512, 3, 8)])
def test_signed_product_panels_preserve_codes_and_reserve_only_packed_bytes(k, count, radix):
    from shifter.weights.adapters.native_artifact.layouts import signed_product_panel_bytes
    from shifter.weights.adapters.sq.prepare import pack_balanced_panels, signed_nibbles

    n = 128
    rng = np.random.default_rng(93)
    main = rng.integers(0, 256, (n, k//2), dtype=np.uint8)
    correction = rng.integers(0, 256, (n, k//16), dtype=np.uint8)
    raw = main.tobytes() + correction.tobytes()
    signed_codes = (radix * signed_nibbles(main).astype(np.int16)
                    + np.repeat(signed_nibbles(correction), 8, axis=1))
    data = signed_codes.clip(-128, 127).astype(np.int8).tobytes() + bytes(n*k)

    class Reader:
        def read(self, key):
            assert key == 'operands'
            return raw

    record = dict(name='fixture', shape=(2*n,k))
    spans = [(0, 1, dict(planes='operands', radix=radix, products=count))]
    stride = signed_product_panel_bytes(k, count)
    backing = bytearray(stride + n*k)
    table = pack_balanced_panels(Reader(), record, data, backing, spans)
    assert table.tolist() == [3, stride << 2]
    assert int.from_bytes(backing[:4], 'little') == (count << 8) | radix
    assert backing[4:4+len(raw)] == np.concatenate((main,correction),axis=1).tobytes()
    assert backing[stride:] == data[n*k:]
    assert len(backing) < len(data)
    invalid = bytes([data[0] ^ 1]) + data[1:]
    with pytest.raises(ValueError, match='signed product codes differ'):
        pack_balanced_panels(Reader(), record, invalid, backing, spans)


@pytest.mark.parametrize('encoding,mode', [('sq4-g4-a1s1', 7), ('shi4-g8-a4s0', 8)])
def test_coalesced_channel_panels_preserve_codes_and_packed_extent(encoding, mode):
    from shifter.weights.adapters.sq.prepare import pack_balanced_panels

    n, k = 128, 512
    record = dict(name='fixture', shape=(n, k),
                  packed_segments=[dict(begin=0, end=n, encoding=encoding)])
    payload = np.random.default_rng(44).bytes(n * (k // 32) * 18)
    original, coalesced = bytearray(len(payload) + 256), bytearray(len(payload) + 256)
    assert pack_balanced_panels(None, record, payload, original, ()).tolist() == [3]
    assert pack_balanced_panels(None, record, payload, coalesced, (),
                                coalesce_g4=True).tolist() == [3]
    assert int.from_bytes(coalesced[:4], 'little') == mode << 16
    assert original[4:4 + len(payload)] == payload

    code_end = 16 + n * (k // 32) * 16
    codes = np.frombuffer(coalesced[16:code_end], np.uint8).reshape(k // 32, n, 16)
    states = np.frombuffer(coalesced[code_end:16 + len(payload)], np.uint8).reshape(k // 32, n, 2)
    restored = np.concatenate((codes, states), axis=2).transpose(1, 0, 2)
    assert restored.tobytes() == payload


def test_compact_product_panel_preserves_all_sq2_bits():
    from shifter.weights.adapters.native_artifact.layouts import COMPACT_PRODUCTS_H512
    from shifter.weights.adapters.sq.prepare import native_spec, pack_balanced_panels, select_compact_products

    n, k = 128, 512
    record = dict(
        name='fixture', shape=(n, k), codec='int8-channel-balanced-h512-v1',
        packed_segments=[dict(begin=0, end=n, encoding='sq2-g8-a3s1')],
    )
    rng = np.random.default_rng(93)
    blocks = rng.integers(0, 256, (n, k // 256, 8, 10), dtype=np.uint8)
    values = expand(record, blocks.tobytes())
    main = (values // 8) & 15
    correction = (values[:, ::8] % 8).astype(np.uint8)
    raw = ((main[:, ::2] | main[:, 1::2] << 4).astype(np.uint8).tobytes() +
           (correction[:, ::2] | correction[:, 1::2] << 4).tobytes())

    class ProductReader:
        def read(self, key):
            assert key == 'operands'
            return raw

    reader = ProductReader()
    spans = {'fixture': [(0, 1, dict(planes='operands', radix=8, products=2))]}
    select_compact_products({'weights': [record]}, reader, spans)
    assert spans['fixture'][0][2]['compact']
    assert native_spec(record, 'fixture', reader, spans['fixture']).layout == COMPACT_PRODUCTS_H512.name
    backing = bytearray(blocks.nbytes)
    table = pack_balanced_panels(reader, record, blocks.tobytes(), backing, spans['fixture'])
    assert table.tolist() == [2]

    words = np.frombuffer(backing, '<u4', count=n*k//16).reshape(k//256, n, 8, 2).transpose(1, 0, 2, 3)
    states = np.frombuffer(backing, np.uint8, offset=n*k//4).reshape(k//256, n, 8, 2).transpose(1, 0, 2, 3)
    restored = np.zeros_like(words)
    for bit in range(8):
        restored |= ((words >> (bit*4)) & 3) << (bit*2)
        restored |= ((words >> (bit*4+2)) & 3) << (bit*2+16)
    assert np.array_equal(np.ascontiguousarray(restored).view(np.uint8), blocks[..., :8])
    assert np.array_equal(states, blocks[..., 8:])

    # An alternate signed decomposition with negative corrections needs its original planes.
    main = (main + 1) & 15
    correction = correction | 8
    raw = ((main[:, ::2] | main[:, 1::2] << 4).astype(np.uint8).tobytes() +
           (correction[:, ::2] | correction[:, 1::2] << 4).tobytes())
    legacy_spans = {'fixture': [(0, 1, dict(planes='operands', radix=8, products=2))]}
    select_compact_products({'weights': [record]}, reader, legacy_spans)
    assert not legacy_spans['fixture'][0][2].get('compact')


def test_signed_product_defaults_use_checkpoint_operands():
    from shifter.weights.adapters.native_artifact.layouts import COMPACT_PRODUCTS_H512
    from shifter.weights.adapters.sq.contract import resolve_product_operand
    from shifter.weights.adapters.sq.prepare import native_spec, pack_balanced_panels, product_rows

    n, k = 128, 512
    weight = dict(
        name='fixture', core='core', shape=(n, k), codec='int8-channel-balanced-h512-v1',
        packed_segments=[dict(begin=0, end=n, encoding='sq2-g4-a1s1')],
        input_scale_segments=[dict(begin=0, end=n, scale_index=0)],
    )
    g4 = resolve_product_operand(weight, 0, n*k, {'clip': .75})
    assert g4 == dict(planes='core', products=1, radix=1, clip=.75)
    role = 'text/layers/0/mlp/down'
    metadata = {'weights': [weight], 'parameters': {role: {'tensor': 'fixture'}},
                'product_operands': {role: {'clip': .75}}}
    assert product_rows(metadata, set()) == {}
    selected = product_rows(metadata, {role})
    assert selected['fixture'] == [(0, 1, {**g4, 'from_core': True})]

    with pytest.raises(ValueError, match='canonical packed'):
        resolve_product_operand(weight, 0, n*k, {**g4, 'planes':'sidecar'})

    spans = [(0, 1, g4)]
    data = np.random.default_rng(44).bytes(n*k*10//32)
    backing = bytearray(len(data))
    assert native_spec(weight, 'fixture', None, spans).layout == COMPACT_PRODUCTS_H512.name
    assert pack_balanced_panels(None, weight, data, backing, spans).tolist() == [1]
    blocks = np.frombuffer(data, np.uint8).reshape(n, k // 256, 8, 10)
    states = np.frombuffer(backing, np.uint8, offset=n*k//4).reshape(k//256, n, 8, 2)
    np.testing.assert_array_equal(states.transpose(1, 0, 2, 3), blocks[..., 8:])
    assert len(backing) == len(data)

    signed = dict(planes='sidecar', radix=8, clip=.75)
    assert resolve_product_operand(weight, 0, n*k, signed)['products'] == 2
    assert resolve_product_operand(weight, 0, n*k, {**signed, 'products':3})['products'] == 3
    assert resolve_product_operand(weight, 0, n*k, {**signed, 'radix':16})['products'] == 3


@pytest.mark.parametrize('encoding,radix', [('sq3-g8-a3s1', 8), ('shi4-g8-a4s0', 16)])
def test_derive_signed_products_from_canonical_packed_core(encoding, radix):
    from shifter.weights.adapters.sq.packed_balanced import pack_fields
    from shifter.weights.adapters.sq.prepare import compact_panel_payload, signed_nibbles

    rng = np.random.default_rng(731)
    rows, columns = 128, 512
    limit = 4 if radix == 8 else 8
    base = rng.integers(-limit, limit, (rows, columns), dtype=np.int8)
    states = rng.integers(0 if radix == 8 else -8, 16 if radix == 8 else 8,
                         (rows, columns // 8), dtype=np.int8)
    packed = pack_fields(encoding, base, states)
    main, correction = compact_panel_payload(encoding, packed, columns, {'radix': radix})
    main, correction = signed_nibbles(main), signed_nibbles(correction)
    if radix == 8:
        shift = states >> 3
        np.testing.assert_array_equal(main, (base << np.repeat(shift, 8, axis=1)) + np.repeat(shift, 8, axis=1))
        np.testing.assert_array_equal(correction, ((states & 7) << shift) - 8 * shift)
    else:
        np.testing.assert_array_equal(main, base)
        np.testing.assert_array_equal(correction, states)

@pytest.mark.parametrize('encoding,products,radix,coalesce', [
    ('sq2-g4-a1s1', 1, 1, False),
    ('sq3-g8-a3s1', 2, 8, False),
    ('shi4-g8-a4s0', 3, 16, False),
    ('shi4-g8-a4s0', 3, 16, True),
])
def test_canonical_signed_operands_keep_packed_decode_storage(encoding, products, radix, coalesce):
    from shifter.weights.adapters.sq.packed_balanced import segment_bytes
    from shifter.weights.adapters.sq.prepare import balanced_panels, pack_balanced_panels

    rows, columns = 128, 512
    segment = dict(begin=0, end=rows, encoding=encoding)
    record = dict(name='fixture', shape=(rows, columns), packed_segments=[segment])
    data = np.random.default_rng(74).bytes(segment_bytes(segment, columns))
    spans = [(0, 1, dict(from_core=True, products=products, radix=radix))]
    size = len(data) + 256
    base, with_a4 = bytearray(size), bytearray(size)

    # Compare the same effective interleaving policy in both phases.
    base_table = pack_balanced_panels(None, record, data, base, (),
                                    interleaved=True, coalesce_g4=coalesce)
    a4_table = pack_balanced_panels(None, record, data, with_a4, spans,
                                  interleaved=True, coalesce_g4=coalesce)
    assert balanced_panels(record, spans) == balanced_panels(record, ())
    np.testing.assert_array_equal(a4_table, base_table)
    assert with_a4 == base
