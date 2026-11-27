"""Boundary checks for standard GGUF metadata and packed SQ row recovery."""

from pathlib import Path
import base64
import json
import struct
from types import SimpleNamespace

import numpy as np
import pytest

from shifter.weights.adapters.ggml_qwen35 import Part, Projection, Reader, _change_width
from shifter.weights.gguf import Directory, artifact_schema
from shifter.weights.shifter_gguf import (
    DENSE_TYPES, FIXTURE_PROFILE, MTP_PROPOSAL_KEY, REQUIRED_FEATURES, SCHEMA, SQ_TYPE_IDS,
    read_metadata, read_mtp_proposal,
)


def _string(value):
    data = value.encode()
    return struct.pack("<Q", len(data)) + data


def test_schema_probe_skips_gguf_array_and_string_fields(tmp_path: Path):
    path = tmp_path / "meta.gguf"
    path.write_bytes(
        struct.pack("<4sIQQ", b"GGUF", 3, 0, 3)
        + _string("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 2)
        + _string("token") + _string("é")
        + _string("qwen35.attention.recurrent_layers") + struct.pack("<IIQ??", 9, 7, 2, True, False)
        + _string("shifter.schema") + struct.pack("<I", 8) + _string(SCHEMA)
    )
    assert artifact_schema(path) == SCHEMA
    with path.open("rb") as source:
        directory = Directory(source)
        fields = {key: directory.value(kind) for key, kind in directory.fields()}
    assert fields["tokenizer.ggml.tokens"] == ["token", "é"]
    assert fields["qwen35.attention.recurrent_layers"] == [True, False]


def test_directory_rejects_truncated_packed_payload(tmp_path: Path):
    path = tmp_path / "truncated.gguf"
    header = (struct.pack("<4sIQQ", b"GGUF", 3, 1, 0) + _string("blk.0.ffn_gate.weight")
              + struct.pack("<IQQIQ", 2, 32, 2, 44, 0))
    path.write_bytes(header + bytes((-len(header)) % 32 + 33))
    with path.open("rb") as source:
        with pytest.raises(ValueError, match="truncated GGUF tensor"):
            Directory(source).tensors({44: (32, 17)}, 32)


def test_recover_four_bit_rows_from_five_bit_fused_domain():
    codes = (list(range(-8, 8)) * 2)
    states = 0b11011000
    sq5 = sum((q & 31) << (5 * i) for i, q in enumerate(codes)).to_bytes(20, "little") + bytes([states])
    sq4 = sum((q & 15) << (4 * i) for i, q in enumerate(codes)).to_bytes(16, "little") + bytes([states])
    assert _change_width(np.frombuffer(sq5, "u1").reshape(1, -1), 5, 4).tobytes() == sq4
    unrepresentable = bytes([8]) + sq5[1:]
    with pytest.raises(ValueError, match="cannot be represented"):
        _change_width(np.frombuffer(unrepresentable, "u1").reshape(1, -1), 5, 4)


def test_packed_extents_preserve_logical_order_across_file_regions():
    reader = Reader.__new__(Reader)
    reader.physical = {"gate.weight": SimpleNamespace(offset=1024),
                       "up.weight": SimpleNamespace(offset=2048)}
    gate = Projection("gate", (4,), 64, 4, True)
    up = Projection("up", (4,), 64, 4, True)
    parts = [Part(up, 0, 3, np.array([2, 3, 0])),
             Part(gate, 0, 2, slice(1, 3))]

    assert reader._packed_extents(parts, row_bytes=34, blocks_per_row=2) == (
        (2116, 4), (2048, 2), (1058, 4),
    )


@pytest.mark.parametrize("case,error", [
    ("unknown-schema", "unsupported Shifter GGUF schema"),
    ("unknown-profile", "unsupported Shifter GGUF profile"),
    ("unknown-feature", "unsupported Shifter GGUF required features"),
    ("duplicate-feature", "duplicate or unsupported Shifter GGUF required features"),
    ("wrong-feature-type", "required features must be a string array"),
    ("bad-alignment", "requires 32-byte alignment"),
    ("old-type-id", "unsupported GGUF tensor type 44"),
    ("bad-block-width", "invalid GGUF tensor geometry"),
])
def test_stable_profile_rejects_incompatible_metadata_and_tensor_types(tmp_path, case, error):
    def key(name, kind, value):
        return _string(name) + struct.pack("<I", kind) + value

    features = list(REQUIRED_FEATURES)
    if case == "unknown-feature":
        features[0] = "unsupported-arithmetic-v2"
    elif case == "duplicate-feature":
        features[0] = features[1]
    fields = [
        key("shifter.schema", 8, _string(SCHEMA if case != "unknown-schema" else "shifter-ggml-0.2")),
        key("shifter.profile", 8, _string(FIXTURE_PROFILE if case != "unknown-profile" else "something-else")),
        key("shifter.required_features", 8, _string(features[0])) if case == "wrong-feature-type" else
        key("shifter.required_features", 9, struct.pack("<IQ", 8, len(features)) +
            b"".join(map(_string, features))),
        key("general.alignment", 4, struct.pack("<I", 64 if case == "bad-alignment" else 32)),
    ]
    core = _string("proj.weight") + struct.pack("<IQIQ", 1, 31 if case == "bad-block-width" else 32,
                                               44 if case == "old-type-id" else SQ_TYPE_IDS[4], 0)
    header = struct.pack("<4sIQQ", b"GGUF", 3, 1, len(fields)) + b"".join(fields) + core
    path = tmp_path / "bad.gguf"
    path.write_bytes(header + bytes((-len(header)) % 32 + 32))
    with path.open("rb") as source, pytest.raises(ValueError, match=error):
        directory = Directory(source)
        read_metadata(directory, FIXTURE_PROFILE)
        directory.tensors(DENSE_TYPES, 32)



def test_projection_rejects_missing_companion():
    reader = Reader.__new__(Reader)
    reader.kv = {}
    reader.physical = {"proj.weight": SimpleNamespace(shape=(128, 512), type=SQ_TYPE_IDS[4]),
                       "proj.h512_signs": SimpleNamespace(shape=(512,), type=30)}
    reader._consumed = set()
    with pytest.raises(ValueError, match="invalid tensor proj.scale_in"):
        reader._physical_projection("proj", (128, 512), rotated=True)


def test_dense_proposal_metadata_preserves_indexed_token_order():
    from shifter.weights.adapters.sq.proposal_format import shortlist

    ids = (5, 1, 7, 9)
    proposal = {'format': 'SQ4-G8A1S1',
                'token_ids': base64.b64encode(struct.pack('<4i', *ids)).decode()}
    values = {MTP_PROPOSAL_KEY: json.dumps(proposal)}
    decoded = read_mtp_proposal(values, has_nextn=True)
    assert decoded['format'] == 'SQ4-G8A1S1'
    assert tuple(shortlist(decoded)) == ids
    assert read_mtp_proposal({}, has_nextn=True) is None
    with pytest.raises(ValueError, match='requires a NextN block'):
        read_mtp_proposal(values, has_nextn=False)


def test_dense_proposal_metadata_rejects_duplicate_fields():
    values = {MTP_PROPOSAL_KEY: '{"format":"SQ4-G8A1S1","format":"INT4-H512"}'}
    with pytest.raises(ValueError, match='duplicate JSON field: format'):
        read_mtp_proposal(values, has_nextn=True)
