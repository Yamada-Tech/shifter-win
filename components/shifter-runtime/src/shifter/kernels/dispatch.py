"""Quant-family dispatch using the numerical library's authoritative descriptors."""
from dataclasses import dataclass
from shifter_quant import Format
@dataclass(frozen=True)
class ProjectionDispatch:
    format:Format
    passes:int
    prefill:str
    @property
    def family(self):return 'SQ' if self.format.shift_bits else 'SHI'

def projection_dispatch(format,*,passes=2):
    if not isinstance(format,Format):
        format=Format.from_dict(format) if isinstance(format,dict) else Format.parse(format)
    if format is None:raise ValueError('INT8 auxiliary is not an SQ/SHI descriptor')
    if type(passes) is not int or passes not in (1,2,3):raise ValueError('invalid SHI product count')
    fast=format.shift_bits==0 and format.base_bits<=4
    return ProjectionDispatch(format,passes if fast else 1,f'shi-{passes}p-a4' if fast else 'integer-a8')
