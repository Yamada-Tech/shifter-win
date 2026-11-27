"""Reject unsupported numerical requests before model materialization."""
from pathlib import Path
import pytest
from shifter.recipes.contracts import Artifact,RecipeContext
from shifter.recipes.shifter.qwen3_5.cuda import RECIPE

def context(profile):
    artifact=Artifact(Path('model.gguf'),'qwen3_5',False,{'default':None},{
        'artifact_format':'shifter','weights':[{'codec':'sq4-g8-a1s1-v1'}],
        'config':{'vocab_size':256,'max_position_embeddings':8192},
        'contract':{'required_features':['protected-a8']},
        'model_components':{'text':{'proposal':{'domain':'indexed','rows':128}}, 'mtp':{'target':'text'}}})
    return RecipeContext(artifact,profile,Path('.'))

def test_default_and_explicit_kv_are_visible_in_plan():
    assert RECIPE.resolve(context({})).configuration['kv_dtype']=='int8-protected'
    assert RECIPE.resolve(context({'kv_cache':{'dtype':'auto'}})).configuration['kv_dtype']=='int8-protected'
    assert RECIPE.resolve(context({'kv_cache':{'dtype':'int8-protected'}})).configuration['kv_dtype']=='int8-protected'
    assert RECIPE.resolve(context({'kv_cache':{'rotation':'none'}})).configuration['kv_dtype']=='bf16'
    assert RECIPE.resolve(context({'kv_cache':{'dtype':'bf16'}})).configuration['kv_dtype']=='bf16'
    assert RECIPE.resolve(context({'kv_cache':{'dtype':'bfloat16'}})).configuration['kv_dtype']=='bf16'


def test_ignored_profile_settings_are_visible(caplog):
    plan = RECIPE.resolve(context({
        'packed_replay_inputs': False, 'kv_cache': {'unused': True},
        'precision': {'unused': True},
    }))
    assert plan.configuration['kv_dtype'] == 'int8-protected'
    assert 'native recipe uses packed replay inputs' in caplog.text
    assert "Unknown KV cache setting 'unused'" in caplog.text
    assert "Unknown precision setting 'unused'" in caplog.text


@pytest.mark.parametrize('profile',[
    {'kv_cache':{'dtype':'int4'}},{'kv_cache':{'dtype':'fp8'}},{'kv_cache':{'rotation':'qk'}},
    {'precision':{'activations':'bf16'}},{'linear_backend':'marlin'},
    {'vision':{'enabled':True}},{'context_size':9000},
    {'scheduling':{'prefill_chunk_size':127}},
    {'scheduling':{'max_sequences':9}},
    {'speculative':{'method':'mtp','max_tokens':6}},
    {'sampling_backend':'torch'},{'sampling_backend':'flashinfer'},
])
def test_unsupported_requests_fail_during_resolution(profile):
    with pytest.raises(ValueError):RECIPE.resolve(context(profile))

@pytest.mark.parametrize('codec', ['nvfp4', 'fp8_e4m3fn_row_bf16', 'fp8_e4m3fn_block128x128_bf16'])
def test_vendor_low_precision_weights_require_conversion_before_serving(codec):
    c = context({})
    c.artifact.metadata['weights'] = [{'codec': codec}]
    with pytest.raises(ValueError, match=f'Convert {codec} before serving'):
        RECIPE.resolve(c)


def test_preserved_components_are_outside_text_codec_selection():
    c = context({})
    c.artifact.metadata['weights'] += [{'name': 'vision', 'codec': 'nvfp4'},
                                       {'name': 'draft', 'codec': 'fp8_e4m3fn_row_bf16'}]
    c.artifact.metadata['weight_components'] = {
        'vision': {'vision'},
        'draft': {'dflash2'},
    }
    assert RECIPE.resolve(c).configuration['kv_dtype'] == 'int8-protected'
    c.artifact.metadata['weight_components']['vision'].add('text')
    with pytest.raises(ValueError, match='Convert nvfp4 before serving'):
        RECIPE.resolve(c)


def test_groupwise_integer_projection_requires_migration_for_an_active_component():
    c = context({})
    c.artifact.metadata['weights'] += [{'name': 'draft', 'codec': 'int8-g32-fp16-v1'}]
    c.artifact.metadata['weight_components'] = {'draft': {'mtp'}}
    with pytest.raises(ValueError, match=r'groupwise integer weights.*draft'):
        RECIPE.resolve(c)
    c.profile['speculative'] = {'method': 'none'}
    assert RECIPE.resolve(c).configuration['mtp_depth'] == 0


def test_mtp_reuses_lm_head_even_with_legacy_proposal_metadata():
    default=RECIPE.resolve(context({}))
    full=RECIPE.resolve(context({'speculative':{'method':'mtp','mtp_draft_head':'full'}}))
    assert not default.configuration['mtp_optimized']
    assert default.configuration['mtp_depth'] == 3
    assert not full.configuration['mtp_optimized']
    assert full.configuration['mtp_depth']==3


def test_mtp_depth_can_be_set_without_enabling_mtp_explicitly():
    plan = RECIPE.resolve(context({'speculative': {'max_tokens': 2}}))
    assert plan.configuration['mtp_depth'] == 2


@pytest.mark.parametrize('settings,expected_warning', [
    ({}, 'MTP3 unavailable'),
    ({'method': 'mtp', 'max_tokens': 2, 'mtp_draft_arithmetic': 'bf16'}, 'MTP2 unavailable'),
    ({'method': 'none'}, None),
])
def test_missing_mtp_draft_block_falls_back_to_standard_decode(settings, expected_warning, caplog):
    c = context({'speculative': settings})
    del c.artifact.metadata['model_components']['mtp']
    plan = RECIPE.resolve(c)
    assert plan.configuration['mtp_depth'] == 0
    assert not plan.configuration['mtp_optimized']
    if expected_warning:
        assert expected_warning in caplog.text
        assert 'Using standard decode.' in caplog.text
    else:
        assert not caplog.records


def test_incompatible_native_device_fails_before_artifact_preparation(monkeypatch):
    from types import SimpleNamespace
    import shifter
    fake=SimpleNamespace(device_capabilities=lambda ordinal:{'name':'Test GPU','compatible':False,
        'architecture':'sm_86','compiled_architecture':'sm_120a'})
    import shifter.installation.native_components as components
    monkeypatch.setattr(components, 'component_availability', lambda device: {'status': 'compatible'})
    monkeypatch.setattr(shifter,'_cuda',fake,raising=False)
    plan=RECIPE.resolve(context({}))
    with pytest.raises(RuntimeError,match='incompatible with sm_86'):
        RECIPE.prepare(plan)


def test_three_product_profile_requires_explicit_shi_artifact():
    assert RECIPE.resolve(context({})).configuration['shi_execution']=='artifact'
    with pytest.raises(ValueError,match='requires SHI4'):
        RECIPE.resolve(context({'shi_execution':'three-product-dynamic'}))
    with pytest.raises(ValueError,match='unknown SHI'):
        RECIPE.resolve(context({'shi_execution':'dynamic'}))
    c=context({'shi_execution':'three-product-dynamic'})
    c.artifact.metadata['weights']=[{'codec':'balanced-shi4-g8-v1','shape':[34816,5120]}]
    assert RECIPE.resolve(c).configuration['shi_execution']=='three-product-dynamic'


def test_public_profile_defaults_resolve_native_recipe():
    from shifter.configuration import Profile
    profile=Profile(model=Path('model.gguf'))
    plan=RECIPE.resolve(context(profile.model_dump()))
    assert plan.configuration['shi_execution']=='artifact'
    assert plan.configuration['device']==0
    assert profile.linear_backend=='native'


def test_three_product_rejects_unknown_geometry_before_loading():
    c=context({'shi_execution':'three-product-dynamic'})
    from shifter.weights.projection_views import ProjectionOperand, ProjectionUse

    c.artifact.metadata['weights'] = [{'codec': 'balanced-shi4-g8-v1', 'shape': [127, 512]}]
    operand = ProjectionOperand('x', 'balanced-shi4-g8-v1', None, (127, 512), (0, 127 * 512),
                                (), 'identity', ())
    c.artifact.metadata['projection_uses'] = (ProjectionUse('text/x', 'text/hidden', 'a4', (operand,), ()),)
    with pytest.raises(ValueError, match='no compatible kernel'):
        RECIPE.resolve(c)


def test_mtp_supports_prepared_sequence_capacity():
    plan=RECIPE.resolve(context({'speculative':{'method':'mtp'},'scheduling':{'max_sequences':8}}))
    assert plan.configuration['capacity']==8
    assert plan.configuration['mtp_depth']==3


def test_output_row_limit_covers_full_mtp_batch():
    from shifter.configuration import Profile

    profile = Profile(model=Path('model.gguf'), speculative={'method': 'mtp'},
                      scheduling={'max_sequences': 8, 'max_output_rows': 32})
    plan = RECIPE.resolve(context(profile.model_dump()))
    assert plan.configuration['output_capacity'] == 32
    profile.scheduling['max_output_rows'] = 31
    with pytest.raises(ValueError, match='max_output_rows'):
        RECIPE.resolve(context(profile.model_dump()))


def test_int8_kv_defaults_to_full_head_rotation():
    assert RECIPE.resolve(context({'kv_cache':{'dtype':'int8'}})).configuration['kv_dtype']=='int8'
    plan=RECIPE.resolve(context({'kv_cache':{'dtype':'int8','rotation':'qkv'}}))
    assert plan.configuration['kv_dtype']=='int8'
    assert RECIPE.resolve(context({'kv_cache':{'dtype':'int8','rotation':'hadamard','group_size':None}})).configuration['kv_dtype']=='int8'


@pytest.mark.parametrize('dtype', ['int8', 'int8-protected'])
@pytest.mark.parametrize('kv', [
    {'rotation': 'none'}, {'rotation': 'qk'},
    {'rotation': 'qkv', 'group_size': 64}, {'rotation': 'qkv', 'scale': 2},
])
def test_int8_kv_does_not_silently_select_grouped_or_unrotated_arithmetic(dtype, kv):
    with pytest.raises(ValueError, match='one scale per vector'):
        RECIPE.resolve(context({'kv_cache': {'dtype': dtype, **kv}}))



def test_legacy_optimized_proposal_mode_is_rejected():
    c = context({'speculative': {'method': 'mtp'}})
    c.artifact.metadata['parameters'] = frozenset({'text/output_head'})
    plan = RECIPE.resolve(c)
    assert not plan.configuration['mtp_optimized']
    c.profile['speculative']['mtp_draft_head'] = 'optimized'
    with pytest.raises(ValueError, match='Expected SQx'):
        RECIPE.resolve(c)



@pytest.mark.parametrize('declared,requested,expected', [
    ('SQ4-G8A1S1', None, 'SQ4-G8A1S1'),
    ('INT4-H512', None, 'INT4-H512'),
    ('SQ4-G8A1S1', 'auto', 'SQ4-G8A1S1'),
    ('INT4-H512', 'auto', 'INT4-H512'),
    ('INT4-H512', 'sq3-g8-a3s1', 'SQ3-G8A3S1'),
    ('SQ4-G8A1S1', 'int4', 'INT4-H512'),
    ('INT4-H512', 'INT3-H256', 'INT3-H256'),
    ('SQ4-G8A1S1', 'full', None),
])
def test_mtp_proposal_format_comes_from_gguf_or_user(declared, requested, expected):
    speculative = {'method': 'mtp'}
    if requested is not None:
        speculative['mtp_draft_head'] = requested
    c = context({'speculative': speculative})
    c.artifact.metadata['mtp_proposal'] = {'format': declared}
    plan = RECIPE.resolve(c)
    assert plan.configuration.get('mtp_proposal_format') == expected
    assert plan.configuration['mtp_optimized'] == (expected is not None)
    assert plan.configuration.get('mtp_draft_arithmetic') == ('int8' if expected else None)


def test_mtp_proposal_can_use_bf16_arithmetic():
    c = context({'speculative': {'method': 'mtp', 'mtp_draft_head': 'auto',
                                 'mtp_draft_arithmetic': 'bf16'}})
    c.artifact.metadata['mtp_proposal'] = {'format': 'INT4-H512'}
    plan = RECIPE.resolve(c)
    assert plan.configuration['mtp_proposal_format'] == 'INT4-H512'
    assert plan.configuration['mtp_draft_arithmetic'] == 'bf16'


@pytest.mark.parametrize('head,arithmetic,message', [
    ('full', 'bf16', 'requires a generated MTP proposal head'),
    ('INT4', 'fp16', 'must be int8 or bf16'),
])
def test_mtp_proposal_arithmetic_rejects_unavailable_modes(head, arithmetic, message):
    c = context({'speculative': {'method': 'mtp', 'mtp_draft_head': head,
                                 'mtp_draft_arithmetic': arithmetic}})
    with pytest.raises(ValueError, match=message):
        RECIPE.resolve(c)


def test_projection_activation_limits_preserve_artifact_permissions():
    from shifter.weights.projection_views import ProjectionOperand, ProjectionUse

    c = context({'precision': {'projections': {'text/x': 'a16'}}})
    operand = ProjectionOperand('x', 'sq4-g8-a1s1-v1', None, (128, 512), (0, 65536),
                                ((0, 128, 0),), 'identity', ())
    c.artifact.metadata['projection_uses'] = (ProjectionUse('text/x', 'text/hidden', 'a8',
                                                              (operand,), ()),)
    assert RECIPE.resolve(c).configuration['projection_activation_limits'] == {'text/x': 'a16'}
    c.profile['precision']['projections']['text/x'] = 'a4'
    result = RECIPE.resolve(c).configuration
    assert result['projection_activation_limits'] == {}
    deviation = result['projection_activation_limit_deviations']['text/x']
    assert deviation['requested'] == 'a4'
    assert deviation['effective'] == ('a8',)


def test_a4_verifier_preparation_depends_on_workload_and_explicit_override():
    from shifter.configuration.verifier import a4_verification_enabled

    config = {'capacity': 8, 'mtp_depth': 3}
    assert a4_verification_enabled(config)
    assert a4_verification_enabled({'capacity': 7, 'mtp_depth': 4})
    assert not a4_verification_enabled({**config, 'capacity': 7})
    assert not a4_verification_enabled({**config, 'mtp_depth': 0})
    assert not a4_verification_enabled({**config, 'verifier_activation': 'a8'})


def test_signed_product_operands_can_be_prepared_for_verification_only():
    from types import SimpleNamespace
    from shifter.configuration.activation import resolve_projection_precision

    operands = ('signed/core', 1, 1, 0.9)
    staged_operands = ('', 3, 16, 0.9)
    uses = (
        SimpleNamespace(role='text/x', product_operands=operands),
        SimpleNamespace(role='text/y', product_operands=staged_operands),
    )
    settings = resolve_projection_precision({}, uses, prepare_a4_verifier=True)
    assert settings['signed_product_operands'] == {'text/x': operands}
    assert settings['signed_products_mode'] == 'a8'
    prefill = resolve_projection_precision({'signed_products': 'a4'}, uses, prepare_a4_verifier=True)
    assert prefill['signed_product_operands'] == {'text/x': operands, 'text/y': staged_operands}
    assert 'signed_product_operands' not in resolve_projection_precision({'signed_products': 'a8'}, uses,
                                                                         prepare_a4_verifier=True)


def test_legacy_activation_controls_are_resolved_per_plan(monkeypatch):
    monkeypatch.setenv('SHIFTER_NATIVE_PQUANT_HEAD_INT8', '1')
    defaults = RECIPE.resolve(context({})).configuration
    explicit = RECIPE.resolve(context({'precision': {
        'head_int8_activations': True, 'a4_outlier_count': 16, 'a4_affine': False,
    }})).configuration
    assert defaults['activation_controls'] == {
        'head_int8_activations': False, 'a4_outlier_count': 0, 'a4_affine': True,
    }
    assert explicit['activation_controls'] == {
        'head_int8_activations': True, 'a4_outlier_count': 16, 'a4_affine': False,
    }
    assert set(defaults['activation_control_sources'].values()) == {'recipe default'}
    assert set(explicit['activation_control_sources'].values()) == {'user specification'}


def test_invalid_explicit_a4_outlier_count_fails_resolution():
    with pytest.raises(ValueError, match='precision.a4_outlier_count'):
        RECIPE.resolve(context({'precision': {'a4_outlier_count': 64}}))


def test_packed_a8_layout_default_and_explicit_pins():
    from shifter.kernels.cuda import (
        PACKED_ROW_MAJOR, PACKED_TILED, PACKED_WEIGHTS_ROLE, prefer_interleaved_packed_a8,
    )

    assert prefer_interleaved_packed_a8('sm_89', 1, 3, {})
    assert not prefer_interleaved_packed_a8('sm_89', 4, 3, {})
    assert prefer_interleaved_packed_a8('sm_86', 1, 3, {})
    assert not prefer_interleaved_packed_a8('sm_86', 2, 3, {})
    assert not prefer_interleaved_packed_a8('sm_86', 1, 0, {})
    assert not prefer_interleaved_packed_a8('sm_89', 1, 3, {PACKED_WEIGHTS_ROLE: PACKED_ROW_MAJOR})
    assert prefer_interleaved_packed_a8('sm_86', 1, 3, {PACKED_WEIGHTS_ROLE: PACKED_TILED})
