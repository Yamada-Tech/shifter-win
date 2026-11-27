"""Prepare the SHI MLP region's declared activation and correction policy.

The native region owns fused gate/up, correction products and the BF16 output
boundary. Preparation binds its numerical policy before graph capture or serving.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class ShiMlpRegion:
    execution: str = 'artifact'

    def __post_init__(self):
        if self.execution not in ('artifact', 'three-product-dynamic'):
            raise ValueError('unknown SHI execution profile')

    @property
    def id(self):
        return 'shifter/shi/mlp/' + self.execution

    def prepare(self, program, clipping):
        """Bind immutable clipping/auxiliary operands to the native fused region."""
        if clipping or self.execution == 'three-product-dynamic':
            program.configure_shi4(clipping, self.execution == 'three-product-dynamic')
