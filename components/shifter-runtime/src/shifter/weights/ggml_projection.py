"""Read portable Shifter projections and evaluate their floating-input reference."""

from dataclasses import dataclass

import numpy as np

from .ggml_codecs import Arithmetic, Codec, codec_for, decode_packed
from .gguf import Directory, Tensor
from .shifter_gguf import read_metadata

PROFILE = "shifter-projections"
FEATURES = ("channel-scales-v1", "packed-projection-v1", "row-domains-v1", "signed-hadamard-v1")


def _layout(file_type):
    codec = codec_for(file_type)
    return codec.layout if codec else None


@dataclass(frozen=True)
class Projection:
    weight: Tensor
    codec: Codec
    arithmetic: Arithmetic
    domains: tuple[int, ...]
    hadamard_block: int
    input_scale: Tensor
    output_scale: Tensor
    signs: Tensor | None
    pre_scale: Tensor | None
    clip: Tensor | None


class Reader:
    """Inspect typed weights and read individual rows without expanding a whole model."""

    def __init__(self, path):
        self.file = open(path, "rb")
        try:
            directory = Directory(self.file)
            self.metadata = read_metadata(directory, PROFILE, required=FEATURES)
            self.tensors = directory.tensors({0: (1, 4), 30: (1, 2)}, 32, codec_layout=_layout)
            self.projections = {}
            self._used = set()
            self._keys = set()
            for name, tensor in self.tensors.items():
                if name.endswith(".weight"):
                    self.projections[name] = self._projection(name, tensor)
            self.logical_parts = self._logical_projections()
            metadata_keys = {key for key in self.metadata if key.startswith("shifter.projection.")}
            if not self.projections or self._used != self.tensors.keys() or self._keys != metadata_keys:
                raise ValueError("unbound Shifter projection tensor or metadata")
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self.file.close()

    def _logical_projections(self):
        prefix, suffix = "shifter.projection.", ".parts"
        logical = {}
        for key, parts in self.metadata.items():
            if not (key.startswith(prefix) and key.endswith(suffix)):
                continue
            name = key[len(prefix):-len(suffix)]
            if (not name.endswith(".weight") or name in self.projections
                    or not isinstance(parts, list) or len(parts) < 2 or len(set(parts)) != len(parts)
                    or any(part not in self.projections for part in parts)):
                raise ValueError(f"invalid Shifter logical projection: {name}")
            shapes = [self.projections[part].weight.shape for part in parts]
            if len({(shape[:-2], shape[-1]) for shape in shapes}) != 1:
                raise ValueError(f"incompatible Shifter logical projection shapes: {name}")
            self._keys.add(key)
            logical[name] = tuple(parts)
        return logical

    def _projection(self, name, tensor):
        codec = codec_for(tensor.type)
        if codec is None or len(tensor.shape) not in (2, 3):
            raise ValueError(f"invalid Shifter projection weight: {name}")
        n, k = tensor.shape[-2:]
        axes = tensor.shape[:-2]
        key = "shifter.projection." + name

        def field(suffix, default=None):
            full = key + "." + suffix
            if full in self.metadata:
                self._keys.add(full)
            return self.metadata.get(full, default)

        words = field("arithmetic")
        if not codec.grouped and words is not None:
            raise ValueError("plain INT projections cannot declare grouped arithmetic")
        arithmetic = Arithmetic.from_words(words if codec.grouped else [0, 0, 0, 0, 0], codec)
        domains = field("rows", [n])
        if (not isinstance(domains, list) or any(type(v) is not int or v <= 0 for v in domains)
                or sum(domains) != n or (axes and len(domains) != 1)):
            raise ValueError("invalid Shifter row domains")
        h = field("hadamard_block", 0)
        if type(h) is not int or (h and (h < 2 or h & (h - 1) or k % h)):
            raise ValueError("invalid Shifter Hadamard block")
        self._used.add(name)
        prefix = name.removesuffix(".weight")

        def companion(suffix, shape, *, dtype=30, optional=False):
            companion_name = prefix + suffix
            entry = self.tensors.get(companion_name)
            if entry is None and optional:
                return None
            if entry is None or entry.type != dtype or entry.shape != shape:
                raise ValueError(f"missing or invalid Shifter companion: {companion_name}")
            self._used.add(companion_name)
            return entry

        input_axes = (axes if axes else (len(domains),)) + (k,)
        pre = companion(".scale_pre", input_axes, optional=True) if h else None
        clip = (companion(".a4_clip", input_axes[:-1] + (2,), dtype=0, optional=True)
                if codec.grouped and codec.bits <= 4 and not codec.shift else None)
        if clip:
            values = np.frombuffer(self._bytes(clip.offset, clip.nbytes), dtype="<f4")
            if not np.all((values > 0) & (values <= 1)):
                raise ValueError("invalid Shifter clipping fractions")
        return Projection(tensor, codec, arithmetic, tuple(domains), h,
                          companion(".scale_in", input_axes), companion(".scale_out", axes + (n,)),
                          companion(".hadamard_signs", input_axes) if h else None, pre, clip)

    def _bytes(self, offset, size):
        self.file.seek(offset)
        data = self.file.read(size)
        if len(data) != size:
            raise ValueError("truncated Shifter projection")
        return data

    def _row_bytes(self, projection, expert, start, stop):
        n, k = projection.weight.shape[-2:]
        experts = projection.weight.shape[0] if len(projection.weight.shape) == 3 else 1
        if not 0 <= expert < experts or not 0 <= start < stop <= n:
            raise ValueError("Shifter projection row range is out of bounds")
        elements, block_bytes = projection.codec.layout
        stride = k // elements * block_bytes
        return self._bytes(projection.weight.offset + (expert * n + start) * stride,
                           (stop - start) * stride)

    def decode_rows(self, name, start, stop, *, expert=0):
        if name in self.logical_parts:
            parts = self.logical_parts[name]
            counts = [self.projections[part].weight.shape[-2] for part in parts]
            if not 0 <= start < stop <= sum(counts):
                raise ValueError("Shifter logical row range is out of bounds")
            result = []
            offset = 0
            for part, count in zip(parts, counts, strict=True):
                first, last = max(0, start - offset), min(count, stop - offset)
                if first < last:
                    result.append(self.decode_rows(part, first, last, expert=expert))
                offset += count
            return np.concatenate(result, axis=0)
        projection = self.projections[name]
        data = self._row_bytes(projection, expert, start, stop)
        return decode_packed(projection.codec, projection.arithmetic, data,
                             columns=projection.weight.shape[-1])

    def _companion(self, tensor, expert, start, size, width):
        offset = tensor.offset + (expert * width + start) * 2
        words = np.frombuffer(self._bytes(offset, size * 2), dtype="<u2")
        return (words.astype("<u4") << 16).view("<f4")

    def reference(self, name, inputs, *, expert=0):
        """Floating-input reference with at most 128 decoded weight rows at once."""
        if name in self.logical_parts:
            return np.concatenate([self.reference(part, inputs, expert=expert)
                                   for part in self.logical_parts[name]], axis=-1)
        p = self.projections[name]
        n, k = p.weight.shape[-2:]
        inputs = np.atleast_2d(np.asarray(inputs, dtype=np.float64))
        if inputs.ndim != 2 or inputs.shape[-1] != k:
            raise ValueError("Shifter input width differs from projection")
        experts = p.weight.shape[0] if len(p.weight.shape) == 3 else 1
        if not 0 <= expert < experts:
            raise ValueError("Shifter expert is out of bounds")
        output = np.empty((len(inputs), n), dtype=np.float32)
        out_scale = self._companion(p.output_scale, expert, 0, n, n)
        if not np.isfinite(out_scale).all():
            raise ValueError("nonfinite Shifter output scale")
        start = 0
        for d, count in enumerate(p.domains):
            scale = self._companion(p.input_scale, expert, d*k, k, len(p.domains)*k)
            if not np.isfinite(scale).all():
                raise ValueError("nonfinite Shifter input scale")
            values = inputs
            if p.signs:
                signs = self._companion(p.signs, expert, d*k, k, len(p.domains)*k)
                if not np.isin(signs, (-1, 1)).all():
                    raise ValueError("invalid Shifter Hadamard signs")
                if p.pre_scale:
                    pre = self._companion(p.pre_scale, expert, d*k, k, len(p.domains)*k)
                    if not np.isfinite(pre).all():
                        raise ValueError("nonfinite Shifter pre-rotation scale")
                    values = inputs * pre
                values = values * signs
                span = 1
                while span < p.hadamard_block:
                    pairs = values.reshape(-1, 2, span)
                    left, right = pairs[:, 0].copy(), pairs[:, 1].copy()
                    pairs[:, 0], pairs[:, 1] = left + right, left - right
                    span *= 2
                values /= p.hadamard_block ** 0.5
            values = values * scale
            end = start + count
            for row in range(start, end, 128):
                stop = min(row + 128, end)
                weights = self.decode_rows(name, row, stop, expert=expert)
                output[:, row:stop] = (values @ weights.T) * out_scale[row:stop]
            start = end
        return output
