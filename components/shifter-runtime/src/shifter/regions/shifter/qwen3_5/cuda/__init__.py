"""Qwen3.5 native CUDA region composition.

Attention projection and GDN state/update boundaries are architecture-specific.
MLP compositions reuse the shared SwiGLU implementations.
"""
from types import MappingProxyType
from shifter.regions.shared.cuda import CudaRegions, SHARED_MLP_BINDINGS

QWEN_MIXER_BINDINGS = MappingProxyType({
    'attention': 'shifter/regions/cuda/qwen/attention-v1',
    'gdn': 'shifter/regions/cuda/qwen/gdn-v1',
})
REGION_BINDINGS = MappingProxyType({**QWEN_MIXER_BINDINGS, **SHARED_MLP_BINDINGS})


class Qwen35Regions(CudaRegions):
    implementations = REGION_BINDINGS
