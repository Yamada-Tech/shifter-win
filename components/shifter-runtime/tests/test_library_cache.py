"""Canonical operands survive backend preparation, including rejected policies."""
import struct
import numpy as np
import pytest
from shifter_quant import Format,QuantizedTensor
from shifter.weights.adapters.native_artifact.library import encode,numeric_format,geometry
from shifter.weights.adapters.native_artifact.layouts import encoded_size

@pytest.mark.parametrize('fmt',[Format.shi(b,g,a) for b,g,a in [(2,4,2),(3,2,1),(4,8,4)]]+[Format.sq(b,16,2,2) for b in range(2,7)])
@pytest.mark.parametrize('rotation',[False,True])
def test_canonical_core_and_companions(fmt,rotation):
    n,k=256,512;info=fmt.info;rng=np.random.default_rng(12)
    q=rng.integers(-(1<<(fmt.base_bits-1)),1<<(fmt.base_bits-1),(n,k),dtype=np.int8)
    r=np.zeros((n,k//info.group_size),np.int8)
    x=QuantizedTensor.from_codes(q,r,fmt,scale_in=np.stack([np.ones(k),np.full(k,.5)]),
        segments=[(0,128,0),(128,n,1)],signs=np.ones(k) if rotation else None)
    x.metadata={'static_clipping':[.5,.875]}
    name,layout,raw=encode(x,passes=3)
    g=geometry(numeric_format(name),(n,k),rotation)
    assert encoded_size(layout,name,(n,k))==len(raw)==g['payload_bytes']
    assert raw[128:128+x.data.size]==x.data.tobytes()
    panels=np.frombuffer(raw,'<u2',count=2*(128+k),offset=g['scale_offset']).reshape(2,128+k)
    np.testing.assert_array_equal(panels[:,:128],x.scale_out.reshape(2,128))
    np.testing.assert_array_equal(panels[:,128:],x.scale_in)
    np.testing.assert_array_equal(np.frombuffer(raw,'<f4',count=2,offset=g['clipping_offset']),[.5,.875])
    assert struct.unpack_from('<Q4I',raw)==(0x31504c515348,3,0,5,256)
    assert not any(raw[24:128])

@pytest.mark.parametrize('options',[{'passes':0},{'passes':4},{'protection':-1},{'protection':257},{'a8_min_tokens':0},{'a8_min_tokens':256,'a4_min_tokens':5},{'passes':True}])
def test_invalid_dispatch_rejected(options):
    x=QuantizedTensor.from_codes(np.zeros((128,512),np.int8),np.zeros((128,64),np.int8),Format.shi(3,8,2))
    with pytest.raises(ValueError):encode(x,**options)

@pytest.mark.parametrize('name',['shq_0','shq_zzzzzzzzzzzzzzzz','shq_ffffffffffffffff'])
def test_unknown_codecs_rejected(name):
    with pytest.raises(ValueError):numeric_format(name)
