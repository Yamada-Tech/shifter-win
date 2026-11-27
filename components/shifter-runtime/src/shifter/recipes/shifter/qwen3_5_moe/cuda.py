"""Qwen3.5 MoE Shifter-format native CUDA recipe."""
from shifter.recipes.shifter.cuda import ShifterCudaRecipe


class Qwen35MoeRecipe(ShifterCudaRecipe):
    id = 'shifter/qwen3_5_moe/cuda'
    architecture = 'qwen3_5_moe'

    @staticmethod
    def region_type():
        from shifter.regions.shifter.qwen3_5_moe.cuda import Qwen35MoeRegions
        return Qwen35MoeRegions


RECIPE = Qwen35MoeRecipe()
