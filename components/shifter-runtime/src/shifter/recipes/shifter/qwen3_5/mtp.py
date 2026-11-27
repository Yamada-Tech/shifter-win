"""Qwen native speculation uses the shared CUDA transaction adapter."""

from shifter.recipes.types.cuda.speculation import MtpExecution, MtpSession

__all__ = ["MtpExecution", "MtpSession"]
