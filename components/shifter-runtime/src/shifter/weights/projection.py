"""Read portable projection operands into the numerical library's tensor type."""
import numpy as np
from shifter_quant import Format,QuantizedTensor

def read_projection(reader,name):
    """Borrow an engine model reader; return an owned numerical tensor.

    File validation belongs to the reader. Codec arithmetic and packed-buffer
    validation belong to shifter-quant. No numerical fitting is performed.
    """
    records={r['name']:r for r in reader.meta['weights']}
    if name not in records:raise KeyError(name)
    r=records[name]
    fmt=Format.from_dict(r['format']) if 'format' in r else Format.parse(r['codec'])
    n,k=r['shape']
    output=np.frombuffer(reader.read(r['output_scale']),'<u2').reshape(n).astype(np.uint16)
    inputs=np.frombuffer(reader.read(r['input_scale']),'<u2').reshape(-1,k).astype(np.uint16)
    segments=[(s['begin'],s['end'],s['scale_index']) for s in r['input_scale_segments']]
    signs=None
    if 'signs' in r:
        words=np.frombuffer(reader.read(r['signs']),'<u2').astype(np.uint32)
        signs=(words<<16).view(np.float32)
    result=QuantizedTensor(fmt,(n,k),reader.read(r['core']),scale_out=output,
        scale_in=inputs,segments=segments,signs=signs,scale_words=True)
    if 'static_clipping' in r:
        result.metadata={'static_clipping':list(r['static_clipping'])}
    return result
