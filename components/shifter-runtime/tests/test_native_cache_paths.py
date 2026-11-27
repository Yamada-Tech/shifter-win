"""Prepared caches are private and rebuildable from a portable artifact."""
from shifter.weights.adapters.native_artifact.cache import CACHE_NAME, prepared_artifact


def test_new_cache_uses_current_name(tmp_path):
    assert prepared_artifact(tmp_path) == tmp_path / CACHE_NAME
    assert not (tmp_path / CACHE_NAME).exists()


def test_historical_filename_is_ignored(tmp_path):
    old = tmp_path / 'model.ninfer'
    old.write_bytes(b'existing packed weights')
    assert prepared_artifact(tmp_path) == tmp_path / CACHE_NAME
    assert old.read_bytes() == b'existing packed weights'
