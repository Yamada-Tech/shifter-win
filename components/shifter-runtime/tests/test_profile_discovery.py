"""Profile listing reads data and reports pending preparation without importing recipes."""
import json
import pytest

from shifter.cli import main


def test_profiles_list_is_data_only_and_does_not_echo_credentials(tmp_path, capsys, monkeypatch):
    import shifter.recipes.catalog as catalog
    monkeypatch.setattr(catalog, 'import_module', lambda *_: (_ for _ in ()).throw(AssertionError('implementation import')))
    (tmp_path/'valid.yaml').write_text('model: model.gguf\nserver:\n  api_key: secret-value\n')
    (tmp_path/'invalid.yaml').write_text('model: model.gguf\nserver:\n  api_key: [secret-value]\n')
    (tmp_path/'malformed.yaml').write_text('model: model.gguf\nserver:\n  api_key: [secret-value\n')
    assert main(['profiles', 'list', '--directory', str(tmp_path)]) == 0
    text = capsys.readouterr().out
    assert 'secret-value' not in text
    rows = json.loads(text)
    assert {r['status'] for r in rows} == {'invalid', 'pending_preparation'}
    assert [r['status'] for r in rows].count('invalid') == 2
    assert next(r for r in rows if r['status'] == 'pending_preparation')['candidates']


@pytest.mark.parametrize("settings,valid", [
    ("  api_key: secret-value", True),
    ("  api_key: [secret-value]", False),
    ("  api_key: [secret-value", False),
    ("  api_key: secret-value\n  api_key: duplicate", False),
])
def test_profile_validation_redacts_credentials(tmp_path, capsys, settings, valid):
    path = tmp_path / "profile.yaml"
    path.write_text(f"model: model.gguf\nserver:\n{settings}\n")
    assert main(["profile", str(path)]) == (0 if valid else 1)
    output = capsys.readouterr()
    assert "secret-value" not in output.out + output.err
    if valid:
        assert json.loads(output.out)["server"]["api_key"] == "**********"
    else:
        assert output.err


def test_unknown_pinned_recipe_is_not_reported_as_compatible(tmp_path, capsys):
    (tmp_path/'profile.json').write_text(json.dumps({'model': 'model.gguf', 'recipe': 'missing'}))
    assert main(['profiles', 'list', '--directory', str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)[0]['status'] == 'incompatible'


def test_recipe_listing_uses_only_declared_component_diagnostics(capsys, monkeypatch):
    from shifter.recipes import resolution
    from shifter.recipes.catalog import RecipeDeclaration

    probes = []

    def availability():
        probes.append('component')
        return {'status': 'compatible'}

    plain = RecipeDeclaration('plain-fixture', 'fixture', 'unused:recipe', 'plain')
    custom = RecipeDeclaration('custom-fixture', 'fixture', 'unused:recipe', 'custom',
                               inspect_component=availability)
    shared = RecipeDeclaration('shared-fixture', 'fixture', 'unused:recipe', 'custom',
                               inspect_component=availability)

    monkeypatch.setattr(resolution, 'builtin_recipes', lambda: [plain])
    assert main(['recipes', 'list']) == 0
    assert json.loads(capsys.readouterr().out)[0]['native_component'] is None
    assert probes == []

    monkeypatch.setattr(resolution, 'builtin_recipes', lambda: [plain, custom, shared])
    assert main(['recipes', 'list']) == 0
    rows = json.loads(capsys.readouterr().out)
    assert [row['native_component'] for row in rows] == [
        None, {'status': 'compatible'}, {'status': 'compatible'},
    ]
    assert probes == ['component']
