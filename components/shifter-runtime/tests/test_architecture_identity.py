"""Future model families must never be silently classified as Qwen."""
import pytest
from shifter.weights.inspection import architecture_identity


@pytest.mark.parametrize('config,expected', [
    ({'model_type': 'llama', 'num_experts': 64}, 'llama'),
    ({'model_type': 'mixtral', 'architectures': ['MixtralForCausalLM']}, 'mixtral'),
    ({'architectures': ['OtherMoeForCausalLM']}, 'OtherMoeForCausalLM'),
    ({'model_type': 'qwen3_5_text', 'architectures': ['Qwen3_5ForCausalLM']}, 'qwen3_5'),
    ({'model_type': 'qwen3_5_moe_text', 'architectures': ['Qwen3_5MoeForCausalLM']}, 'qwen3_5_moe'),
])
def test_declared_architecture_is_preserved(config, expected):
    assert architecture_identity(config) == expected


@pytest.mark.parametrize('config', [
    {}, {'architectures': 'Qwen3_5ForCausalLM'},
    {'model_type': 'llama', 'architectures': ['Qwen3_5ForCausalLM']},
    {'architectures': ['Qwen3_5ForCausalLM', 'Qwen3_5MoeForCausalLM']},
])
def test_invalid_or_conflicting_metadata_is_rejected(config):
    with pytest.raises(ValueError):
        architecture_identity(config)
