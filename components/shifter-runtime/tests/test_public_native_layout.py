"""Public native execution has component ownership and standalone build inputs."""
from pathlib import Path
try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]


def test_native_recipe_interface_has_no_python_dependency():
    header = ROOT / 'src/shifter/recipes/shifter/qwen3_5/cuda.h'
    implementation = header.with_suffix('.cpp')
    for path in (header, implementation):
        source = path.read_text()
        assert '#include <pybind11' not in source
        assert 'py::' not in source
    assert 'class PreparedRecipe' in header.read_text()


def test_root_build_uses_component_owned_sources():
    source = (ROOT / 'CMakeLists.txt').read_text()
    assert 'add_subdirectory(csrc/' not in source
    assert 'src/shifter/recipes/shifter/qwen3_5/cuda.cpp' in source
    assert 'src/shifter/processing/cuda/native/binding.cpp' in source
    assert not (ROOT / 'csrc').exists()


def test_sdist_and_license_paths_exist():
    config = tomllib.loads((ROOT / 'pyproject.toml').read_text())['tool']['scikit-build']
    for pattern in config['sdist']['include']:
        assert list(ROOT.glob(pattern)), pattern
    included = {p.resolve() for pattern in config['wheel']['license-files'] for p in ROOT.glob(pattern)}
    required = [ROOT/'LICENSE', ROOT/'NOTICE', ROOT/'third_party/attribution/native-cuda-LICENSE']
    required += [p for p in (ROOT/'third_party').rglob('*') if p.is_file() and 'LICENSE' in p.name]
    assert all(p.resolve() in included for p in required)


def test_generic_build_helpers_do_not_select_gpu_or_host_scope():
    # Specialization requirements are owned by their component, not shared helpers.
    for path in (ROOT / 'cmake/cuda').glob('*.cmake'):
        source = path.read_text()
        assert 'CMAKE_SYSTEM_NAME STREQUAL' not in source
        assert 'set(CMAKE_CUDA_ARCHITECTURES 120a)' not in source
