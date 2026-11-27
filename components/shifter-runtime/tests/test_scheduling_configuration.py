import pytest
from pydantic import ValidationError

from shifter.configuration import Profile


def test_scheduling_profile_accepts_settled_controls():
    profile = Profile(
        model="model.gguf",
        scheduling={
            "max_sequences": 4,
            "max_batch_tokens": 2048,
            "prefill_chunk_size": 512,
            "chunked_prefill": True,
        },
    )
    assert profile.scheduling["max_sequences"] == 4


@pytest.mark.parametrize("scheduling", [
    {"max_sequences": 0},
    {"max_sequences": "auto"},
    {"max_batch_tokens": False},
    {"prefill_chunk_size": 16, "max_batch_tokens": 8},
    {"prefill_chunk_size": 8, "chunked_prefill": False},
    {"policy": "custom"},
])
def test_scheduling_profile_rejects_invalid_or_unsettled_controls(scheduling):
    with pytest.raises(ValidationError):
        Profile(model="model.gguf", scheduling=scheduling)


def test_recurrent_checkpoint_profile_accepts_settled_triggers():
    profile = Profile(
        model="model.gguf",
        recurrent_checkpoints={
            "token_ids": [13, 42],
            "boundaries": ["prefill_end", "turn_end"],
        },
    )
    assert profile.recurrent_checkpoints["token_ids"] == [13, 42]


@pytest.mark.parametrize("checkpoints", [
    {"token_ids": [-1]},
    {"token_ids": [1, 1]},
    {"token_ids": "1"},
    {"boundaries": ["request_end"]},
    {"boundaries": ["turn_end", "turn_end"]},
    {"interval": 8},
])
def test_recurrent_checkpoint_profile_rejects_ambiguous_controls(checkpoints):
    with pytest.raises(ValidationError):
        Profile(model="model.gguf", recurrent_checkpoints=checkpoints)
