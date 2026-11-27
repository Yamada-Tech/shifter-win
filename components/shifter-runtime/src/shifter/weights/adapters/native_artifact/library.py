"""Engine preparation for canonical shifter-quant tensor operands.

This is a private backend cache layout, not a portable quantization codec.
Packing and arithmetic remain owned by shifter-quant.
"""
from dataclasses import dataclass
import ctypes as C
import re
import struct
import numpy as np

@dataclass(frozen=True)
class LibraryFormat:
    name: str
    selector: int

def numeric_format(name):
    if not re.fullmatch(r"shq_[0-9a-f]{16}", name):
        raise ValueError("invalid library codec selector")
    from shifter_quant import _binding as B
    selector=int(name[4:],16)
    info=B.Info();info.struct_size=C.sizeof(info)
    B.check(B.get_info(selector,C.byref(info)))
    return LibraryFormat(name,selector)

def initialize_native(module):
    # Bind the exact already imported numerical library, not a searched system
    # soname or an artifact-supplied executable path.
    from shifter_quant import _binding as B
    module.initialize_quant_library(str(B.lib._name))

def geometry(format,shape,rotation=False):
    if not isinstance(format,LibraryFormat):raise ValueError("library layout requires a library codec")
    if len(shape)!=2 or any(type(v) is not int or v<=0 for v in shape):raise ValueError("library matrix requires positive N,K")
    n,k=shape
    if n%128 or k%512:raise ValueError("library backend layout requires M128/K512 panels")
    from shifter_quant import _binding as B
    count=C.c_size_t();B.check(B.packed_size(format.selector,n,k,C.byref(count)))
    scales=(128+count.value+255)//256*256
    clips=scales+(n//128)*(128+k)*2
    signs=clips+n//128*4
    return dict(core_offset=128,core_bytes=count.value,scale_offset=scales,
                clipping_offset=clips,sign_offset=signs,payload_bytes=signs+(k*2 if rotation else 0))

def encode(tensor,*,passes=2,protection=0,a8_min_tokens=5,a4_min_tokens=256,hadamard_block=0):
    """Preserve canonical codes/companions; add explicit engine dispatch policy."""
    tensor.validate()
    for value in (passes,protection,a8_min_tokens,a4_min_tokens):
        if type(value) is not int:raise ValueError("integer policy required")
    if not 1<=passes<=3 or not 0<=protection<=256 or not 1<=a8_min_tokens<=a4_min_tokens<=2**32-1:
        raise ValueError("invalid library projection policy")
    n,k=tensor.shape
    from shifter_quant import _binding as B
    selector, _ = B.CODECS[tensor.codec]
    fmt=numeric_format(f"shq_{selector:016x}")
    rotated=tensor.signs is not None
    layout="shifter_library_h512_v1" if rotated else "shifter_library_v1"
    g=geometry(fmt,tensor.shape,rotated)
    raw=bytearray(g['payload_bytes'])
    if hadamard_block and (rotated or type(hadamard_block) is not int or
                           not 2 <= hadamard_block <= 4096 or hadamard_block & (hadamard_block-1)
                           or k % hadamard_block):
        raise ValueError('invalid generic Hadamard block')
    struct.pack_into('<Q5I',raw,0,0x31504c515348,passes,protection,a8_min_tokens,a4_min_tokens,hadamard_block)
    raw[128:128+g['core_bytes']]=tensor.data.tobytes()
    panels=np.empty((n//128,128+k),dtype='<u2');panels[:,:128]=tensor.scale_out.reshape(-1,128)
    clips=np.ones(n//128,dtype='<f4')
    factors=getattr(tensor,'metadata',{}).get('static_clipping',[1.]*len(tensor.segments))
    if len(factors)!=len(tensor.segments) or any(not np.isfinite(f) or not 0<f<=1 for f in factors):raise ValueError("invalid static clipping factors")
    for (begin,end,index),factor in zip(tensor.segments,factors):
        if begin%128 or end%128:raise ValueError("scale segments must preserve M128 panels")
        panels[begin//128:end//128,128:]=tensor.scale_in[index]
        clips[begin//128:end//128]=factor
    raw[g['scale_offset']:g['clipping_offset']]=panels.tobytes()
    raw[g['clipping_offset']:g['sign_offset']]=clips.tobytes()
    if rotated:
        signs=(tensor.signs.astype(np.float32).view(np.uint32)>>16).astype('<u2')
        raw[g['sign_offset']:]=signs.tobytes()
    return fmt.name,layout,bytes(raw)

def replace_projection_parents(source,destination,replacements,*,policies=None):
    """Prepare full parent replacements without changing model traversal/bindings.

    Keys are source tensor object IDs. Each replacement is a QuantizedTensor
    with identical logical shape. Logical row slices continue to share a parent.
    This copies a backend cache; it never modifies its input or quantizes weights.
    """
    from pathlib import Path
    from .reader import Artifact
    from .writer import ArtifactWriter
    from .schema import TensorSpec,ResourceSpec,TensorObject
    if Path(source).resolve()==Path(destination).resolve():raise ValueError('source and destination must differ')
    policies=policies or {}
    if set(policies)-set(replacements):raise ValueError('policy without replacement')
    with Artifact(source) as model:
        if set(replacements)-set(model.by_id):raise ValueError('unknown replacement parent')
        prepared={}
        for name,tensor in replacements.items():
            parent=model.by_id[name]
            if not isinstance(parent,TensorObject) or tuple(parent.shape)!=tuple(tensor.shape):raise ValueError('replacement parent shape differs')
            prepared[name]=encode(tensor,**policies.get(name,{}))
        specs=[]
        for obj in model.objects:
            if obj.id in prepared:
                fmt,layout,_=prepared[obj.id];specs.append(TensorSpec(obj.id,obj.shape,fmt,layout))
            elif isinstance(obj,TensorObject):specs.append(TensorSpec(obj.id,obj.shape,obj.format,obj.layout))
            else:specs.append(ResourceSpec(obj.id,obj.bytes,obj.encoding))
        d=model.directory
        with ArtifactWriter(destination,specs,components=d.components,bindings=d.bindings,uses=d.uses,
                            metadata=d.metadata,provenance=d.provenance) as writer:
            for obj in model.objects:
                writer.write_object(obj.id,prepared[obj.id][2] if obj.id in prepared else model.iter_object(obj.id))
    return Path(destination)
