"""Independent arithmetic checks for the numerical-library device adapter."""
from contextlib import contextmanager

import numpy as np
import pytest
from shifter_quant.cuda import DeviceBuffer, Linear, available

torch=pytest.importorskip('torch')
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not available(),
    reason="CUDA device and CUDA-enabled Shifter Quant required",
)

@contextmanager
def projection_buffer(weights, capacity, *, activation, phased=False, **kwargs):
    with Linear(weights, activation=activation, phased=phased, **kwargs) as plan:
        modes = ("a4", "a8", "a16") if phased else (None,)
        size = max(plan.workspace_bytes(capacity, activation=mode) for mode in modes)
        with DeviceBuffer(size, device=0) as scratch:
            try:
                yield plan, scratch
            finally:
                torch.cuda.synchronize()


def project(plan, scratch, x, output=None, *, activation=None):
    if output is None:
        output = torch.empty((x.shape[0], plan.shape[0]), dtype=torch.float32, device=x.device)
    plan.run_device(
        x.data_ptr(), output.data_ptr(), x.shape[0], scratch, dtype="bfloat16",
        stream=torch.cuda.current_stream(x.device).cuda_stream, activation=activation,
    )
    return output


@pytest.mark.parametrize('activation',('a8','a16'))
@pytest.mark.parametrize('selector',((2,4,2,2),(3,2,1,1),(4,8,1,1),(5,16,2,2),(6,32,1,1),(2,2,1,0),(3,2,1,0),(4,8,1,0)))
def test_device_projection_and_graph(activation,selector):
    from shifter_quant import Format,QuantizedTensor
    rng=np.random.default_rng(812)
    bits,group,append,shift=selector
    fmt=Format.sq(bits,group,append,shift) if shift else Format.shi(bits,group,append)
    bits=fmt.base_bits
    q=rng.integers(-(1<<(bits-1)),1<<(bits-1),size=(128,512),dtype=np.int8)
    g=rng.integers(-1 if not fmt.shift_bits else 0,1 if not fmt.shift_bits else (1<<(fmt.append_bits+fmt.shift_bits)),size=(128,512//fmt.group_size),dtype=np.int8)
    weights=QuantizedTensor.from_codes(q,g,fmt)
    with projection_buffer(weights, 16, activation=activation) as (plan, scratch):
        x=torch.tensor(rng.normal(size=(8,512)),device='cuda',dtype=torch.bfloat16)
        operands=torch.tensor(weights.decode_operands().astype(np.float32),device='cuda')
        z=x.float()
        if activation=='a8':
            scale=(z.abs().amax(-1,keepdim=True)/127).clamp_min(1e-30)
            expected=((z/scale).round().clamp(-127,127)@operands.T)*scale
        else:expected=z@operands.T
        output=torch.empty((8,128),device='cuda',dtype=torch.float32)
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):project(plan, scratch, x, output)
        torch.cuda.current_stream().wait_stream(stream)
        torch.testing.assert_close(output,expected,rtol=5e-5,atol=.003)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):project(plan, scratch, x, output)
        graph.replay();torch.cuda.synchronize()
        torch.testing.assert_close(output,expected,rtol=5e-5,atol=.003)
        del graph


def _a4_codes(values, levels=7, clip=.875):
    scale=np.maximum(np.abs(values).max(-1,keepdims=True)*np.float32(clip)/np.float32(levels),np.float32(1e-30))
    return np.rint(values/scale).clip(-7,7).astype(np.int32),scale


@pytest.mark.parametrize('bits,group,correction_bits',((2,2,1),(3,4,1),(4,8,4),(2,8,2),(3,16,3),(4,4,2)))
@pytest.mark.parametrize('passes',(1,2,3))
def test_shi_a4_product_profiles(bits,group,correction_bits,passes):
    from shifter_quant import Format,QuantizedTensor
    rng=np.random.default_rng(9831)
    fmt=Format.shi(bits,group,correction_bits)
    q=rng.integers(-(1<<(bits-1)),1<<(bits-1),(128,512),dtype=np.int8)
    r=rng.integers(-(1<<(correction_bits-1)),1<<(correction_bits-1),(128,512//group),dtype=np.int8)
    correction=r.astype(np.int32).clip(-7,7)
    weight_radix=1<<correction_bits
    w=QuantizedTensor.from_codes(q,r,fmt)
    x=torch.tensor(rng.normal(size=(17,512)),device='cuda',dtype=torch.bfloat16)
    z=x.float().cpu().numpy();base=q.astype(np.int32).clip(-7,7)
    a,sa=_a4_codes(z)
    radix=1
    extra=0
    if passes==3:
        radix=4
        sa=np.maximum(np.abs(z).max(-1,keepdims=True)*np.float32(.875)/np.float32(29),np.float32(1e-30))
        grouped=(z/sa).reshape(17,512//group,group)
        choices=np.arange(-2,2,dtype=np.float32)
        codes=np.rint((grouped[:,:,None,:]-choices[None,None,:,None])/4).clip(-7,7).astype(np.int32)
        errors=((grouped[:,:,None,:]-(4*codes+choices[None,None,:,None]))**2).sum(-1)
        selected=errors.argmin(-1)
        u=choices[selected].astype(np.int32)
        a=np.take_along_axis(codes,selected[:,:,None,None],axis=2)[:,:,0,:].reshape(17,512)
        sums=(4*a.reshape(17,512//group,group).sum(-1)+group*u).astype(np.float32)*sa
        ws=np.maximum(np.abs(base.reshape(128,512//group,group).sum(-1)).max(-1,keepdims=True).astype(np.float32)/7,np.float32(1e-30))
        wb=np.rint(base.reshape(128,512//group,group).sum(-1).astype(np.float32)/ws).clip(-7,7).astype(np.int32)
        extra=weight_radix*(u@wb.T).astype(np.float32)*sa*ws.T
    else:sums=z.reshape(17,512//group,group).sum(-1)
    expected=weight_radix*radix*(a@base.T).astype(np.float32)*sa
    if passes>=2:
        ac,sc=_a4_codes(sums)
        expected+=(ac@correction.T).astype(np.float32)*sc
    expected+=extra
    with projection_buffer(w, 17, activation='a4', passes=passes, clipping_factor=.875) as (plan, scratch):
        actual=project(plan, scratch, x).cpu().numpy()
        np.testing.assert_allclose(actual,expected,rtol=8e-5,atol=.01)


def test_phased_projection_reuses_weights_and_reports_actual_arithmetic():
    from shifter_quant import Format, QuantizedTensor
    rng=np.random.default_rng(83)
    weights=QuantizedTensor.from_codes(
        rng.integers(-4,4,(128,512),dtype=np.int8),
        rng.integers(-1,1,(128,256),dtype=np.int8), Format.shi(3,2,1))
    x=torch.tensor(rng.normal(size=(8,512)),device='cuda',dtype=torch.bfloat16)
    with projection_buffer(weights, 16, activation='a4', passes=2, phased=True) as (shared, scratch):
        resident_bytes = shared.info['resident_bytes']
        for activation in ('a4', 'a8', 'a16'):
            with projection_buffer(weights, 16, activation=activation, passes=2) as (fixed, fixed_scratch):
                assert torch.equal(project(shared, scratch, x, activation=activation),
                                   project(fixed, fixed_scratch, x))
                assert shared.execution(8, activation=activation) == fixed.execution(8)
        assert shared.info['resident_bytes'] == resident_bytes
        with pytest.raises(ValueError):
            project(shared, scratch, x, activation='fp8')
