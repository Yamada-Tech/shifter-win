"""Read typed GGUF banks through the common SQ native preparation interface."""

from dataclasses import dataclass
import hashlib
import mmap
from pathlib import Path

from shifter.weights.ggml_codecs import Codec, codec_for
from shifter.weights.gguf import Directory
from shifter.weights.shifter_gguf import read_json_object, read_metadata
from .sq import contract
from .sq.deferred_cache import fingerprint_file
from .sq.packed_balanced import _format, segment_bytes

PROFILE = "qwen35-mapped-sq"
FEATURES = ("channel-scales-v1", "packed-projection-v1", "qwen-projection-map-v1",
            "row-domains-v1", "signed-hadamard-v1")
SQ_VERSION = contract.FORMAT_VERSION
_TYPES = {0: (1, 4), 24: (1, 1), 26: (1, 4), 30: (1, 2)}


@dataclass(frozen=True)
class Plane:
    name: str
    shape: tuple[int, ...]
    type: int
    nbytes: int


def _expert_banks(meta):
    """Find contiguous banked experts and preserve the expert axis on disk."""
    shapes = {r["name"]: r["shape"] for r in meta["weights"]}
    experts = {}
    config = meta["model_components"]["text"]["config"]
    count = config.get("num_experts")
    for role, binding in meta["parameters"].items():
        before, sep, rest = role.partition("/experts/")
        if not sep:
            continue
        index, _, operation = rest.partition("/")
        part, = binding["parts"]
        name = part["tensor"]
        begin, end = part["range"]
        n, k = shapes[name]
        span = end - begin
        rows = span // k
        paired = operation in ("gate", "up") and n == rows * count * 2
        start = (2 * int(index) + (operation == "up")) if paired else int(index)
        if span % k or begin != start * span or n != rows * count * (2 if paired else 1):
            raise ValueError(f"non-contiguous routed expert bank: {role}")
        signature = before, "gate_up" if paired else operation, rows * (2 if paired else 1)
        previous = experts.setdefault(name, signature)
        if previous != signature:
            raise ValueError("inconsistent routed expert bank")
    return experts


def _geometry(encoding):
    d = _format(encoding).as_dict()
    return Codec(d["base_bits"], d["group_size"], d["append_bits"], d["shift_bits"])


def planes_for(meta):
    """Determine the complete typed tensor directory using only logical descriptors."""
    core = {r["core"]: r for r in meta["weights"]}
    experts = _expert_banks(meta)
    planes = {}
    for s in meta["storage"]:
        name, shape = s["name"], tuple(s["shape"])
        record = core.get(name)
        if record and "packed_segments" in record:
            values = []
            _, k = record["shape"]
            for i, seg in enumerate(record["packed_segments"]):
                encoding = seg["encoding"]
                dtype = Codec(8, grouped=False) if encoding == "int8" else _geometry(encoding)
                values.append(Plane(f"{name}.part.{i}", (seg["end"] - seg["begin"], k),
                                    dtype.file_type, segment_bytes(seg, k)))
            planes[name] = tuple(values)
            continue
        physical = name
        dtype = s["type"]
        if record and record["name"] in experts:
            before, operation, rows = experts[record["name"]]
            layer = (meta["model_components"]["text"]["config"]["num_hidden_layers"]
                     if before.startswith("mtp/") else int(before.split("/")[2]))
            physical = f"blk.{layer}.ffn_{operation}_exps.weight"
            n, k = shape
            shape = (n // rows, rows, k)
        if record and record["codec"] in contract.SQ_CODECS:
            dtype = Codec(contract.SQ_CODECS[record["codec"]], 8, 1, 1).file_type
        elif record and record["codec"] in contract.CHANNEL_CODECS and dtype == 24:
            dtype = Codec(8, grouped=False).file_type
        planes[name] = (Plane(physical, shape, dtype, s["bytes"]),)
    return planes


def codec_layout(type_id):
    codec = codec_for(type_id)
    return codec.layout if codec else None


def read_map(kv):
    return read_json_object(kv["shifter.model_map"])


def validate_planes(physical, groups):
    groups = tuple(groups)
    expected = {plane.name: plane for group in groups for plane in group}
    if len(expected) != sum(map(len, groups)) or expected.keys() != physical.keys():
        raise ValueError("incorrect typed GGUF tensor directory")
    for name, want in expected.items():
        have = physical[name]
        if (have.shape, have.type, have.nbytes) != (want.shape, want.type, want.nbytes):
            raise ValueError(f"typed GGUF tensor differs from map: {name}")


class Reader:
    """Validate a logical map against actual typed GGUF tensors before preparing weights."""

    def __init__(self, path):
        self.f = Path(path).open("rb")
        self.mm = None
        try:
            directory = Directory(self.f)
            self.kv = read_metadata(directory, PROFILE, required=FEATURES)
            self.meta = read_map(self.kv)
            self.tensors = {s["name"]: s for s in self.meta["storage"]}
            contract.validate(self.meta, self.tensors)
            config = self.meta["model_components"]["text"]["config"]
            if self.kv["general.architecture"] != architecture(config):
                raise ValueError("GGUF architecture disagrees with its model map")
            self._planes = planes_for(self.meta)
            self.physical = directory.tensors(_TYPES, 32, codec_layout=codec_layout)
            validate_planes(self.physical, self._planes.values())
            self.companions = {w[key] for w in self.meta["weights"] for key in
                               ("input_scale", "output_scale", "signs", "pre_rotation_scale") if key in w}
            self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
            self.meta["model_metadata"]["source_file"] = fingerprint_file(self.f)
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.mm is not None:
            self.mm.close()
            self.mm = None
        self.f.close()

    def _check(self, name):
        digest = hashlib.sha256()
        for p in self._planes[name]:
            t = self.physical[p.name]
            with memoryview(self.mm)[t.offset:t.offset+t.nbytes] as data:
                digest.update(data)
        if digest.hexdigest() != self.tensors[name]["sha256"]:
            raise ValueError("typed GGUF payload checksum differs: " + name)

    def read(self, name):
        self._check(name)
        return b"".join(self.mm[t.offset:t.offset+t.nbytes]
                        for p in self._planes[name] for t in (self.physical[p.name],))

    def direct_tensor_extents(self, name):
        self._check(name)
        t, = (self.physical[p.name] for p in self._planes[name])
        block, size = codec_layout(t.type)
        if block != 32:
            raise ValueError("direct SQ upload requires complete 32-value blocks")
        return ((t.offset, t.nbytes // size),)


def architecture(config):
    model = config.get("model_type")
    if model in ("qwen3_5_moe", "qwen3_5_moe_text"):
        return "qwen35moe"
    if model in ("qwen3_5", "qwen3_5_text"):
        return "qwen35"
    raise ValueError(f"unsupported mapped GGUF architecture {model}")
