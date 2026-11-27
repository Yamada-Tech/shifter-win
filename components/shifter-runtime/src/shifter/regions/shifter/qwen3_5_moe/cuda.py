"""Qwen3.5 MoE native CUDA region composition.

The MoE architecture shares Qwen attention/GDN regions and binds the shared
routing/expert/reduction region, preserving its native fusion boundary.
"""
from shifter.regions.shared.cuda import CudaRegions
from shifter.regions.shifter.qwen3_5.cuda import REGION_BINDINGS


class Qwen35MoeRegions(CudaRegions):
    implementations = REGION_BINDINGS
