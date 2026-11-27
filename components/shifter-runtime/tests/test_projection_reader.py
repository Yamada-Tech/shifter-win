"""Portable numerical payloads must not be refitted by engine adapters."""
from types import SimpleNamespace
import numpy as np
import pytest
from shifter_quant import Format,QuantizedTensor
from shifter.weights.projection import read_projection

@pytest.mark.parametrize('bits',range(2,7))
@pytest.mark.parametrize('group',(2,8,16))
@pytest.mark.parametrize('shift',(0,1))
def test_parameterized_payload_round_trip(bits,group,shift):
    fmt=Format.sq(bits,group,1,shift)
    q=np.tile(np.arange(512,dtype=np.int16)%(1<<bits)-(1<<(bits-1)),(128,1)).astype(np.int8)
    groups=np.zeros((128,512//group),np.int8)
    original=QuantizedTensor.from_codes(q,groups,fmt)
    data={'core':original.data.tobytes(),'co':original.scale_out.tobytes(),'ci':original.scale_in.tobytes()}
    record={'name':'matrix','codec':fmt.name,'format':fmt.as_dict(),'shape':[128,512],
        'core':'core','output_scale':'co','input_scale':'ci','input_scale_segments':[{'begin':0,'end':128,'scale_index':0}]}
    reader=SimpleNamespace(meta={'weights':[record]},read=data.__getitem__)
    observed=read_projection(reader,'matrix')
    assert observed.format.selector==original.format.selector
    np.testing.assert_array_equal(observed.data,original.data)
    np.testing.assert_array_equal(observed.decode_operands(),original.decode_operands())
    np.testing.assert_array_equal(observed.scale_out,original.scale_out)
    np.testing.assert_array_equal(observed.scale_in,original.scale_in)
