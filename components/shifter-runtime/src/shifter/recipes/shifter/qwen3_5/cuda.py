"""Qwen3.5 dense Shifter-format native CUDA recipe."""
from shifter.recipes.shifter.cuda import ShifterCudaRecipe


class Qwen35Recipe(ShifterCudaRecipe):
    id = 'shifter/qwen3_5/cuda'
    architecture = 'qwen3_5'

    @staticmethod
    def region_type():
        from shifter.regions.shifter.qwen3_5.cuda import Qwen35Regions
        return Qwen35Regions


RECIPE = Qwen35Recipe()
