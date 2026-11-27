"""Build an SQ/INT proposal from the model's effective LM-head weights."""

from contextlib import closing, contextmanager, nullcontext
from functools import cache
from pathlib import Path
import tempfile

import numpy as np

from shifter.weights.adapters.sq.contract import BALANCED_CODEC, CHANNEL_CODECS, SQ_CODECS
from shifter.weights.adapters.sq.packed_balanced import decode, segment_bytes
from shifter.weights.adapters.sq.proposal_format import parse_format, shortlist
from shifter.weights.inspection import reader_for

from .layouts import pquant_geometry
from .library import encode
from .reader import Artifact
from .schema import TensorSpec
from .writer import ArtifactWriter


def _portable_rows(reader, read_tensor, record, ids):
    from shifter_quant import Format, _binding as B, hadamard

    n, k = record['shape']
    core = memoryview(read_tensor(record['core']))
    codec = record['codec']
    if codec == 'bf16':
        return B.expand_bf16(np.frombuffer(core, '<u2').reshape(n, k)[ids])
    if codec in SQ_CODECS:
        fmt = Format.sq(SQ_CODECS[codec], 8, 1, 1)
        packed = np.ascontiguousarray(np.frombuffer(core, 'u1').reshape(n, -1)[ids])
        codes = np.empty((len(ids), k), 'i1')
        B.check(B.decode(fmt.selector, len(ids), k, B.ptr(packed), packed.size,
                         B.ptr(codes), codes.size))
    elif codec in CHANNEL_CODECS:
        codes = np.empty((len(ids), k), 'i1')
        offset = 0
        for segment in record.get('packed_segments', [{'begin': 0, 'end': n, 'encoding': 'int8'}]):
            lo, hi, encoding = (segment[key] for key in ('begin', 'end', 'encoding'))
            size = segment_bytes(segment, k)
            mask = (ids >= lo) & (ids < hi)
            if mask.any():
                data = np.frombuffer(core[offset:offset+size], 'u1').reshape(hi-lo, -1)
                selected = np.ascontiguousarray(data[ids[mask]-lo])
                if encoding == 'int8':
                    codes[mask] = selected.view('i1')
                else:
                    out = np.empty((len(selected), k), 'i1')
                    decode(encoding, selected, out)
                    codes[mask] = out
            offset += size
    else:
        raise ValueError(f'MTP proposal cannot derive from LM-head codec {codec}')

    domains = np.empty(n, dtype=np.int32)
    for part in record['input_scale_segments']:
        domains[part['begin']:part['end']] = part['scale_index']
    co = B.expand_bf16(np.frombuffer(read_tensor(record['output_scale']), '<u2'))[ids]
    ci = B.expand_bf16(np.frombuffer(read_tensor(record['input_scale']), '<u2').reshape(-1, k))[domains[ids]]
    values = codes.astype(np.float32) * co[:, None] * ci
    if 'signs' in record:
        signs = B.expand_bf16(np.frombuffer(read_tensor(record['signs']), '<u2'))
        values = hadamard(values, signs, inverse=True)
    if codec == BALANCED_CODEC:
        from shifter.weights.adapters.sq.contract import COMPACT_TRANSFORMS
        scales = B.expand_bf16(np.frombuffer(read_tensor(record['pre_rotation_scale']), '<u2').reshape(-1, k))
        compact = COMPACT_TRANSFORMS in reader.meta['contract']['required_features']
        values *= scales[domains[ids] if compact else ids//128]
    return values


def _native_rows(head, data, ids):
    from shifter_quant import _binding as B

    if head.format != 'pq_int8_channel_bf16' or head.layout != 'pq_channel_m128_v1':
        raise ValueError(f'MTP proposal cannot derive from native LM-head layout {head.layout}')
    n, k = head.shape
    geometry = pquant_geometry(head.format, head.shape)
    codes = np.frombuffer(data, 'i1', count=n*k).reshape(n, k)[ids]
    scales = np.frombuffer(data, '<u2', offset=geometry['scale_offset']).reshape(n//128, 128+k)
    co = B.expand_bf16(scales[ids//128, ids%128])
    ci = B.expand_bf16(scales[ids//128, 128:])
    return codes.astype(np.float32) * co[:, None] * ci


def _hadamard_rows(values, width):
    if values.shape[1] % width:
        raise ValueError('MTP Hadamard size must divide the LM-head input width')
    step = 1
    while step < width:
        pairs = values.reshape(len(values), -1, 2, step)
        low, high = pairs[:, :, 0].copy(), pairs[:, :, 1].copy()
        pairs[:, :, 0] = low + high
        pairs[:, :, 1] = low - high
        step *= 2
    values *= np.float32(width ** -0.5)


def _fit(artifact, source, ids, codec, rotation, device):
    from shifter_quant import QuantizedTensor, quantize

    binding = artifact.directory.bindings['text/output_head']
    head = artifact.object(binding['object'])
    chunks, scales = [], []
    native_rows = head.format == 'pq_int8_channel_bf16' and head.layout == 'pq_channel_m128_v1'
    with (nullcontext() if native_rows else closing(reader_for(source))) as reader:
        if native_rows:
            data = artifact.read_object(head.id)
            read = lambda rows: _native_rows(head, data, rows)
        else:
            binding = reader.meta['parameters']['text/output_head']
            record = next(w for w in reader.meta['weights'] if w['name'] == binding['tensor'])
            read_tensor = cache(reader.read)
            read = lambda rows: _portable_rows(reader, read_tensor, record, rows)

        # One row scale is independent of other batches when input-scale
        # refinement is disabled. Keep reconstruction memory bounded by a batch.
        for lo in range(0, len(ids), 8192):
            values = read(ids[lo:lo+8192])
            if rotation and rotation != 512:
                _hadamard_rows(values, rotation)
            fitted = quantize(values, codec, rotation=rotation == 512,
                              iterations=0, device=f'cuda:{device}')
            chunks.append(fitted.data)
            scales.append(fitted.scale_out)
        return QuantizedTensor(codec, (len(ids), head.shape[1]), np.concatenate(chunks),
                               scale_out=np.concatenate(scales), scale_in=fitted.scale_in,
                               signs=fitted.signs, scale_words=True)


def _publish(artifact, destination, fitted, token_ids, rotation, arithmetic):
    fmt, layout, payload = encode(fitted, a8_min_tokens=1,
                                  hadamard_block=0 if rotation == 512 else int(rotation))
    specs = [TensorSpec('derived/mtp/head', fitted.shape, fmt, layout)]
    if token_ids is not None:
        specs.append(TensorSpec('derived/mtp/token_ids', (len(token_ids),), 'int32', 'contiguous_le_v1'))
    proposal = (
        {'domain': 'full'} if token_ids is None else {'domain': 'indexed', 'rows': len(token_ids)}
    )
    bindings = {'proposal/head': {'object': specs[0].id}}
    if token_ids is not None:
        bindings['proposal/token_ids'] = {'object': specs[1].id}
    activation_policy = 'AllowA8' if arithmetic == 'int8' else 'A16Only'
    uses = [dict(parameter='proposal/head', input='mtp/final_hidden',
                 activation_policy=activation_policy)]
    with ArtifactWriter(destination, specs, components={'text': {'config': {}, 'proposal': proposal}},
                        bindings=bindings, uses=uses,
                        provenance={'base_artifact_id': list(artifact.artifact_id)}) as writer:
        writer.write_object(specs[0].id, payload)
        if token_ids is not None:
            writer.write_object(specs[1].id, token_ids.astype('<i4', copy=False).tobytes())


@contextmanager
def prepare_proposal(prepared, source, cache, format_name, config, device, *, arithmetic='int8'):
    _, codec, rotation = parse_format(format_name)
    with Artifact(prepared) as artifact:
        ids = shortlist(config) if config is not None else None
        if ids is None and 'proposal/token_ids' in artifact.directory.bindings:
            mapping = artifact.directory.bindings['proposal/token_ids']['object']
            ids = np.frombuffer(artifact.read_object(mapping), '<i4')
        vocab = artifact.directory.components['text']['config']['vocab_size']
        if ids is not None and (not len(ids) or len(ids) % 128 or ids.min() < 0 or ids.max() >= vocab
                                or len(np.unique(ids)) != len(ids)):
            raise ValueError('Derived MTP shortlist must contain distinct vocabulary IDs in groups of 128')
        selected = np.arange(vocab, dtype=np.int32) if ids is None else ids
        fitted = _fit(artifact, source, selected, codec, rotation, device)
        with tempfile.TemporaryDirectory(prefix='derived-mtp-', dir=cache) as workspace:
            target = Path(workspace) / 'proposal.cache'
            _publish(artifact, target, fitted, ids, rotation, arithmetic)
            del fitted
            yield target
