"""Compare native prepared three-product operands with the independent tensor math."""
from pathlib import Path
import importlib.util
import subprocess
import sys
import sysconfig

import numpy as np
import pytest

torch = pytest.importorskip('torch')
native = pytest.importorskip('shifter._cuda')
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')


@pytest.fixture(scope='module')
def probe(tmp_path_factory):
    pytest.importorskip('pybind11')
    device = native.device_capabilities(0)
    if not device['compatible'] or device['compiled_architecture'] not in ('120a', '120a-real'):
        pytest.skip('requires the SM120a E0M3 build')
    root = Path(__file__).resolve().parents[1]
    libraries = Path(native.__file__).parent
    build = tmp_path_factory.mktemp('shi-three-probe')
    output = build / ('_three_probe' + sysconfig.get_config_var('EXT_SUFFIX'))
    includes = subprocess.check_output([sys.executable, '-m', 'pybind11', '--includes'], text=True).split()
    from torch.utils.cpp_extension import CUDA_HOME
    if CUDA_HOME is None:
        pytest.skip('CUDA headers required for the test binding')
    subprocess.run([
        'c++', '-O2', '-shared', '-std=c++20', '-fPIC', *includes,
        '-I' + str(root / 'src'), '-I' + str(root / 'src'),
        '-I' + str(Path(CUDA_HOME) / 'include'), str(root / 'tests/native/shi_three_probe.cpp'),
        '-L' + str(libraries), '-lshifter_native_pquant_e0', '-lshifter_native_core',
        '-L' + str(Path(CUDA_HOME) / 'lib64'), '-lcudart',
        '-Wl,-rpath,' + str(libraries), '-o', str(output),
    ], check=True, capture_output=True, text=True)
    spec = importlib.util.spec_from_file_location('_three_probe', output)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('rows,columns', [(34816, 5120), (5120, 17408)])
def test_derived_planes_preserve_reference_rounding(probe, rows, columns):
    rng = np.random.default_rng(81)
    # Include the scalar-division rounding boundary that changes integer codes.
    q = rng.integers(-8, 8, (rows, columns), dtype=np.int8)
    r = rng.integers(-8, 8, (rows, columns // 8), dtype=np.int8)
    def packed(values):
        v = values.astype(np.uint8) & 15
        return (v[:, ::2] | (v[:, 1::2] << 4)).copy()
    channels = torch.ones((rows // 128, 128 + columns), dtype=torch.bfloat16)
    channels[:, :128] = .03125
    raw = probe.prepare(packed(q), packed(r), channels.view(torch.uint16).numpy(), rows, columns)
    q = torch.from_numpy(q).cuda().float().clamp(-7, 7)
    r = torch.from_numpy(r).cuda().float().clamp(-7, 7)
    sums = 16 * q.reshape(rows, columns // 8, 8).sum(-1) + 8 * r
    peak = sums.abs().amax(1)
    best = torch.full_like(peak, float('inf'))
    codes = torch.zeros_like(sums)
    scales = torch.ones_like(peak)
    for alpha in (.5, .625, .75, .875, 1.):
        scale = (peak * alpha / 7).clamp_min(1e-30)
        code = (sums / scale[:, None]).round().clamp(-7, 7)
        loss = (sums - code * scale[:, None]).square().sum(1)
        take = loss < best
        codes = torch.where(take[:, None], code, codes)
        scales = torch.where(take, scale, scales)
        best = torch.minimum(best, loss)
    kc = (columns // 8 + 127) // 128 * 128
    values = torch.cat([torch.nn.functional.pad(r, (0, kc - columns // 8)),
                        torch.nn.functional.pad(codes, (0, kc - columns // 8))], 1).short()
    values = values.abs() + (values < 0) * 8
    expected = (values[:, ::2] | (values[:, 1::2] << 4)).byte().flatten()
    actual = torch.frombuffer(bytearray(raw), dtype=torch.uint8).cuda()
    assert torch.equal(actual[:rows * kc], expected)
    domains = 2 if rows == 34816 else 1
    nr = rows // domains
    co = torch.full((rows,), .03125, device='cuda')
    expected_scales = torch.stack([torch.stack([
        co[d*nr:(d+1)*nr], co[d*nr:(d+1)*nr],
        (co*scales)[d*nr:(d+1)*nr], scales[d*nr:(d+1)*nr].reciprocal(),
    ]) for d in range(domains)])
    assert torch.equal(actual[rows*kc:rows*kc+rows*16].view(torch.float32).reshape(domains, 4, nr), expected_scales)
    assert torch.equal(actual[rows*kc+rows*16:].view(torch.bfloat16), torch.ones(domains*columns, device='cuda', dtype=torch.bfloat16))


def test_compact_g4_one_product_uses_symmetric_e0m3(probe):
    columns, rows, tokens = 5120, 4224, 129
    x = torch.zeros((tokens, columns), device='cuda', dtype=torch.bfloat16)
    x[::2, ::512] = 1
    x[1::2, ::512] = -1
    row = torch.arange(rows, device='cuda').view(rows // 128, 1, 128, 1)
    codes = ((row % 4) * 0x55).expand(rows // 128, columns // 256, 128, 64).byte()
    states = ((row // 4 % 4) * 0x55).expand(rows // 128, columns // 256, 128, 16).byte()
    bank = torch.cat([part.reshape(rows // 128, -1) for part in (codes, states)], dim=1)
    scales = torch.ones((rows // 128, 128 + columns), device='cuda', dtype=torch.bfloat16)
    signs = torch.ones(columns, device='cuda', dtype=torch.bfloat16)
    out = torch.full((tokens, rows), float('nan'), device='cuda', dtype=torch.bfloat16)
    scratch = torch.empty(32 * 1024**2, device='cuda', dtype=torch.uint8)
    probe.project_g4_e0m3(
        *(value.data_ptr() for value in (x, bank, scales, signs, out, scratch)),
        tokens, rows, scratch.numel(), torch.cuda.current_stream().cuda_stream,
    )
    row = row.flatten()
    code = ((row % 4) ^ 2) - 2
    state = row // 4 % 4
    weights = ((2 * code + (state & 1)) << (state >> 1)).clamp(-7, 7)
    # A single impulse per H512 block gives an exactly uniform quantized row.
    rotated = torch.tensor(512**-0.5, device='cuda').bfloat16().float()
    step = rotated * .75 / 7
    polarity = (1 - 2 * (torch.arange(tokens, device='cuda') % 2)).unsqueeze(1)
    expected = (columns * 7 * polarity * weights * step).bfloat16()
    assert torch.equal(out, expected)
