# SPDX-License-Identifier: Apache-2.0
"""Phase selection shares weights without changing independent-plan arithmetic."""
from contextlib import ExitStack

import numpy as np
import pytest
from shifter_quant.cuda import Linear, DeviceBuffer, available

pytestmark = pytest.mark.skipif(not available(), reason='CUDA device required')


@pytest.mark.parametrize('codec,default,passes', [
    ('shi2-g4-int2-v1', 'a4', 1), ('shi3-g2-int1-v1', 'a4', 2),
    ('shi4-g8-v1', 'a4', 3), ('sq5-g8-a1s1-v1', 'a8', 2),
    ('sq6-g8-a1s1-v1', 'a8', 2),
])
def test_explicit_phases_match_fixed_plans_and_graphs(codec, default, passes):
    torch = pytest.importorskip('torch')
    from test_cuda import weights
    w = weights(codec, n=24, k=512)
    policies = ('a4', 'a8', 'a16') if default == 'a4' else ('a8', 'a16')
    clip = .75 if default == 'a4' else 1.
    shared = Linear(w, activation=default, clipping_factor=clip, passes=passes, phased=True)
    references = {a: Linear(w, activation=a, clipping_factor=clip if a == 'a4' else 1., passes=passes) for a in policies}
    scratch = DeviceBuffer(max(shared.workspace_bytes(t, activation=a) for t in (1, 9) for a in policies), device=0)
    try:
        resident = shared.info['resident_bytes']
        assert resident < sum(p.info['resident_bytes'] for p in references.values())
        stream = torch.cuda.Stream()
        for count in (1, 9):
            x = torch.tensor(np.random.default_rng(count).normal(size=(count, 512)), device='cuda', dtype=torch.bfloat16)
            outputs = {a: torch.empty((count, 24), device='cuda', dtype=torch.float32) for a in policies}
            stream.wait_stream(torch.cuda.current_stream())
            expected = {}
            with torch.cuda.stream(stream):
                for a, reference in references.items():
                    temporary = DeviceBuffer(reference.workspace_bytes(count), device=0)
                    try:
                        y = torch.empty_like(outputs[a])
                        reference.run_device(x.data_ptr(), y.data_ptr(), count, temporary, dtype='bfloat16', stream=stream.cuda_stream)
                        stream.synchronize()
                        expected[a] = y
                    finally:
                        temporary.close()
                def run():
                    for a in policies:
                        shared.run_device(x.data_ptr(), outputs[a].data_ptr(), count, scratch, dtype='bfloat16', stream=stream.cuda_stream, activation=a)
                run()
                stream.synchronize()
                for a in policies:
                    assert torch.equal(outputs[a], expected[a])
                    assert shared.execution(count, activation=a) == references[a].execution(count)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    run()
                for _ in range(3):
                    graph.replay()
                stream.synchronize()
                for a in policies:
                    assert torch.equal(outputs[a], expected[a])
            assert shared.info['resident_bytes'] == resident
            assert shared.info['activation'] == default
    finally:
        torch.cuda.synchronize()
        scratch.close()
        shared.close()
        for p in references.values():
            p.close()


def test_fixed_plan_rejects_implicit_precision_change():
    from test_cuda import weights
    with Linear(weights(), activation='a8') as p:
        with pytest.raises((ValueError, RuntimeError)):
            p.workspace_bytes(8, activation='a16')
    with pytest.raises(ValueError):
        Linear(weights(), phased=True, implementation='blas')


@pytest.mark.parametrize('codec,default,passes,cap', [
    ('shi3-g2-int1-v1', 'a4', 2, 0),
    ('sq6-g8-a1s1-v1', 'a8', 1, 16),
    ('sq5-g8-a1s1-v1', 'a16', 1, 0),
])
def test_explicit_phases_without_torch(codec, default, passes, cap):
    """Check compact/BLAS/tiled calls using only the library's pointer API."""
    from test_cuda import weights
    w = weights(codec, n=24, k=512, rotated=not cap)
    policies = ('a4', 'a8', 'a16') if default == 'a4' else ('a8', 'a16')
    clip = .75
    counts = (1, 4, 5, 257)
    with ExitStack() as stack:
        shared = stack.enter_context(Linear(w, activation=default, passes=passes,
                                            clipping_factor=clip, protection_cap=cap,
                                            phased=True))
        references = {
            a: stack.enter_context(Linear(
                w, activation=a, passes=passes,
                clipping_factor=1. if default == 'a4' and a != 'a4' else clip,
                protection_cap=cap if a == 'a8' else 0,
            )) for a in policies
        }
        source = stack.enter_context(DeviceBuffer(max(counts) * 512 * 4))
        output = stack.enter_context(DeviceBuffer(max(counts) * 24 * 4))
        scratch = stack.enter_context(DeviceBuffer(max(
            shared.workspace_bytes(t, activation=a) for t in counts for a in policies
        )))
        resident = shared.info['resident_bytes']
        for count in counts:
            values = np.random.default_rng(count).normal(size=(count, 512)).astype(np.float32)
            values[0, 0] = 128.  # Exercise actual protection in the unrotated A8 case.
            source.upload(values)
            for activation in policies:
                shared.run_device(source.address, output.address, count, scratch,
                                  activation=activation)
                actual = output.download((count, 24))
                expected = references[activation](values)
                np.testing.assert_array_equal(actual, expected)
        assert shared.info['resident_bytes'] == resident
