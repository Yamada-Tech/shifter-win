import pytest
from shifter_quant import Format
from shifter.kernels.dispatch import projection_dispatch
@pytest.mark.parametrize('bits',range(2,7))
@pytest.mark.parametrize('group',(2,4,8,16,32,64))
@pytest.mark.parametrize('append,shift',((1,1),(2,2),(0,1),(3,0)))
def test_parameterized_dispatch(bits,group,append,shift):
    f=Format.sq(bits,group,append,shift)
    route=projection_dispatch(f)
    assert route.format.selector==f.selector
    assert route.family==('SHI' if shift==0 else 'SQ')
@pytest.mark.parametrize('bits',(2,3,4))
@pytest.mark.parametrize('passes',(1,2,3))
def test_all_low_bit_shi_passes(bits,passes):
    route=projection_dispatch(Format.shi(bits,8),passes=passes)
    assert route.prefill==f'shi-{passes}p-a4'
