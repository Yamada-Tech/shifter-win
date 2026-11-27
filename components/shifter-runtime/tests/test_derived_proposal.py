import numpy as np
import pytest

import shifter
from shifter.recipes.shifter.qwen3_5.cuda_program import prepare_program
from shifter.weights.adapters.native_artifact import library
from shifter.weights.adapters.native_artifact.derived_proposal import _publish
from shifter.weights.adapters.native_artifact.library import encode
from shifter.weights.adapters.native_artifact.reader import Artifact
from shifter.weights.adapters.native_artifact.schema import ResourceSpec
from shifter.weights.adapters.native_artifact.writer import ArtifactWriter


@pytest.mark.parametrize(("indexed", "arithmetic"), [(True, "int8"), (False, "bf16")])
def test_derived_proposal_contains_only_its_head_and_mapping(tmp_path, indexed, arithmetic):
    import shifter_quant as sq

    weights = tmp_path / "weights.cache"
    original = bytes(1024 * 1024)
    with ArtifactWriter(weights, [ResourceSpec("base", len(original))],
                        components={"text": {"config": {}}}, bindings={}) as writer:
        writer.write_object("base", original)
    fitted = sq.quantize(np.ones((128, 512), dtype=np.float32), sq.Format.sq(4),
                         iterations=0, device="cpu")
    token_ids = np.arange(128, dtype=np.int32) * 2 if indexed else None
    destination = tmp_path / "proposal.cache"
    with Artifact(weights) as base:
        _publish(base, destination, fitted, token_ids, 512, arithmetic)
        base_id = list(base.artifact_id)
        assert base.read_object("base") == original

    with Artifact(destination) as proposal:
        expected_objects = {"derived/mtp/head"}
        domain = {"domain": "full"}
        if indexed:
            expected_objects.add("derived/mtp/token_ids")
            domain = {"domain": "indexed", "rows": 128}
            np.testing.assert_array_equal(
                np.frombuffer(proposal.read_object("derived/mtp/token_ids"), dtype="<i4"),
                token_ids,
            )
        assert set(proposal.by_id) == expected_objects
        assert proposal.directory.provenance == {"base_artifact_id": base_id}
        assert proposal.directory.components["text"]["proposal"] == domain
        assert proposal.directory.uses[0]["activation_policy"] == (
            "AllowA8" if arithmetic == "int8" else "A16Only"
        )
        assert proposal.read_object("derived/mtp/head") == encode(fitted, a8_min_tokens=1)[2]
        assert destination.stat().st_size < weights.stat().st_size


def test_generated_proposal_initializes_quant_for_native_preparation(monkeypatch):
    class StopAtInitialization(Exception):
        pass

    native = object()

    def initialize(module):
        assert module is native
        raise StopAtInitialization

    monkeypatch.setattr(shifter, "_cuda", native, raising=False)
    monkeypatch.setattr(library, "initialize_native", initialize)
    with pytest.raises(StopAtInitialization):
        prepare_program(None, "weights.cache", proposal_path="proposal.cache")
