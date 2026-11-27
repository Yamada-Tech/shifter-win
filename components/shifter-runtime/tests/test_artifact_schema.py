"""Schema selection uses declared metadata, never matches inside weight bytes."""
import struct

import pytest

from shifter.weights.inspection import _artifact_schema, reader_for
from shifter.weights.shifter_gguf import SCHEMA


def text(value):
    raw = value.encode()
    return struct.pack('<Q', len(raw)) + raw


def envelope(fields):
    return struct.pack('<4sIQQ', b'GGUF', 3, 1, len(fields)) + b''.join(
        text(key) + struct.pack('<I', 8) + text(value) for key, value in fields
    )


def test_declared_schema_after_large_metadata_is_found(tmp_path):
    # Model descriptions may exceed a fixed sniffing window. Seeking over them
    # avoids copying that description into a second large sniffing buffer.
    path = tmp_path / 'model.gguf'
    path.write_bytes(envelope([('shifter.model', 'x' * (17 * 1024 * 1024)),
                               ('shifter.schema', SCHEMA)]) + b'weight payload')
    assert _artifact_schema(path) == SCHEMA


def test_payload_cannot_select_a_reader(tmp_path):
    path = tmp_path / 'model.gguf'
    path.write_bytes(envelope([('general.name', 'model')]) + SCHEMA.encode())
    with pytest.raises(ValueError, match='missing Shifter artifact schema'):
        reader_for(path)


def test_model_name_cannot_override_unknown_schema(tmp_path):
    path = tmp_path / 'model.gguf'
    path.write_bytes(envelope([('general.name', SCHEMA),
                               ('shifter.schema', 'unsupported-version')]))
    with pytest.raises(ValueError, match='unsupported Shifter artifact schema'):
        reader_for(path)


@pytest.mark.parametrize('content', [
    b'', struct.pack('<4sIQQ', b'GGUF', 3, 0, 1),
    struct.pack('<4sIQQ', b'GGUF', 3, 0, 1) + struct.pack('<Q', 2**64 - 1),
    struct.pack('<4sIQQ', b'GGUF', 3, 0, 1) + text('shifter.schema') + struct.pack('<I', 4) + struct.pack('<I', 1),
])
def test_malformed_metadata_fails_before_backend_import(tmp_path, content):
    path = tmp_path / 'bad.gguf'
    path.write_bytes(content)
    with pytest.raises(ValueError):
        reader_for(path)

@pytest.mark.parametrize('schema', ['shi4-portable-0.1', 'shifter-portable-0.2',
                                   'shifter.balanced-shi4-exchange', 'shifter-ggml-qwen35-text-draft-0.1'])
def test_superseded_checkpoints_are_rejected_before_tensor_loading(tmp_path, schema):
    path = tmp_path / 'model.gguf'
    path.write_bytes(envelope([('shifter.schema', schema)]))
    with pytest.raises(ValueError, match='unsupported Shifter artifact schema'):
        reader_for(path)
