"""SHI numerical region binding occurs before execution and preserves companions."""
import pytest
from shifter.regions.shifter.qwen3_5.shi import ShiMlpRegion


class Program:
    def __init__(self):
        self.calls = []

    def configure_shi4(self, clipping, three):
        self.calls.append((clipping, three))


def test_region_preserves_static_companions_and_explicit_product_policy():
    clips = [[.625, .75, .875]]
    static, triple = Program(), Program()
    ShiMlpRegion().prepare(static, clips)
    ShiMlpRegion('three-product-dynamic').prepare(triple, clips)
    assert static.calls == [(clips, False)]
    assert triple.calls == [(clips, True)]
    assert static.calls[0][0] is clips


def test_dynamic_region_delegates_balanced_operand_validation_to_native_owner():
    p = Program()
    ShiMlpRegion('three-product-dynamic').prepare(p, [])
    assert p.calls == [([], True)]
    default = Program()
    ShiMlpRegion().prepare(default, [])
    assert not default.calls
