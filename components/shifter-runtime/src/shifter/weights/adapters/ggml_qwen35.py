"""Map canonical dense GGUF into the native Qwen projection and resource views."""

from dataclasses import dataclass
from math import prod
import json
import mmap
from pathlib import Path

import numpy as np

from shifter.weights.gguf import Directory
from shifter.weights.ggml_codecs import Codec
from shifter.weights.shifter_gguf import (
    DENSE_TYPES, INT_PROFILE, PROFILE, TYPE_BITS, read_metadata, read_mtp_proposal,
)
from .sq.contract import H512_INT8_CODEC, ROTATION
from .sq.deferred_cache import fingerprint_file

VERSION = "ggml-qwen35-0.1"
_INT8 = Codec(8, grouped=False)
_INT8_TYPE = _INT8.file_type
_BITS = TYPE_BITS | {_INT8_TYPE: 8}
_SPLIT = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"


def _require(condition, message):
    if not condition:
        raise ValueError(f"GGML SQ GGUF: {message}")


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _bf16(data):
    bits = np.asarray(data, dtype="<f4").view("<u4")
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype("<u2")


def _change_width(rows, source_bits, target_bits):
    if source_bits == target_bits:
        return rows
    _require(source_bits == 5 and target_bits == 4, "unsupported SQ width conversion")
    blocks = rows.reshape(len(rows), -1, 21)
    result = np.empty((*blocks.shape[:2], 17), dtype="u1")
    for start in range(0, len(rows), 128):
        chunk = blocks[start:start + 128]
        group = chunk[..., :20].reshape(*chunk.shape[:2], 4, 5)
        b0, b1, b2, b3, b4 = (group[..., i] for i in range(5))
        # Each five-byte group contains eight signed five-bit values. Check
        # that bit 4 extends bit 3 before dropping it.
        invalid = (((b0 ^ (b0 >> 1)) & 0x08) | ((b1 ^ (b1 >> 1)) & 0x21) |
                   ((b2 ^ (b2 >> 1)) & 0x04) | ((b3 ^ (b3 >> 1)) & 0x10) |
                   ((b4 ^ (b4 >> 1)) & 0x42) | (((b2 >> 7) ^ b3) & 1))
        _require(not np.any(invalid), "SQ5 domain cannot be represented by its SQ4 bank")
        dest = result[start:start + len(chunk)]
        packed = dest[..., :16].reshape(*chunk.shape[:2], 4, 4)
        packed[..., 0] = (b0 & 15) | ((b0 >> 1) & 0x70) | (b1 << 7)
        packed[..., 1] = ((b1 >> 2) & 15) | ((b1 >> 3) & 0x10) | (b2 << 5)
        packed[..., 2] = (b2 >> 4) | ((b3 << 3) & 0xF0)
        packed[..., 3] = (b3 >> 6) | ((b4 << 2) & 12) | ((b4 << 1) & 0xF0)
        dest[..., 16] = chunk[..., 20]
    return result.reshape(len(rows), -1)


@dataclass(frozen=True)
class Projection:
    prefix: str
    rows: tuple[int, ...]
    width: int
    bits: int
    signed_h512: bool


@dataclass(frozen=True)
class Part:
    projection: Projection
    domain: int
    count: int
    rows: slice | np.ndarray


class Reader:
    """Expose validated logical banks without serializing an intermediate GGUF."""

    def __init__(self, path):
        self.f = Path(path).open("rb")
        self.mm = None
        self.tensors = {}
        self.companions = set()
        self._virtual = {}
        self._extents = {}
        self._consumed = set()
        self._domain_keys = set()
        try:
            directory = Directory(self.f)
            self.kv = read_metadata(directory, (PROFILE, INT_PROFILE))
            self.flat_int8 = self.kv.get("shifter.profile") == INT_PROFILE
            _require(self.kv.get("general.architecture") == "qwen35", "expected dense Qwen3.5")
            _require(self.kv.get("shifter.rotation") == "normalized-signed-hadamard-512"
                     and self.kv.get("shifter.rotation_order") == "signs,hadamard,scale_in",
                     "unsupported transform")
            packed = DENSE_TYPES
            if self.flat_int8:
                packed = {_INT8_TYPE: _INT8.layout}
            self.physical = directory.tensors(
                {0: (1, 4), 30: (1, 2)} | packed, self.kv.get("general.alignment", 32),
            )
            self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
            self.meta = self._normalize()
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.mm is not None:
            self.mm.close()
            self.mm = None
        self.f.close()

    def read(self, name):
        return self._virtual[name]()

    def direct_tensor_extents(self, name):
        return self._extents.get(name)

    def _packed_extents(self, parts, row_bytes, blocks_per_row):
        """Return file ranges in the logical row order of a packed bank."""
        extents = []
        for part in parts:
            physical = self.physical[part.projection.prefix + ".weight"]
            rows = part.rows
            if isinstance(rows, slice):
                runs = [(rows.start, rows.stop - rows.start)]
            else:
                boundaries = np.flatnonzero(np.diff(rows) != 1) + 1
                starts = np.r_[0, boundaries]
                runs = zip(rows[starts], np.diff(np.r_[starts, len(rows)]))
            for first_row, count in runs:
                extents.append((physical.offset + int(first_row) * row_bytes,
                                int(count) * blocks_per_row))
        return tuple(extents)

    def _entry(self, name, size, load):
        _require(name not in self.tensors, f"duplicate logical tensor {name}")
        self.tensors[name] = {"bytes": size}
        self._virtual[name] = load
        return name

    def _tensor(self, name, shape, dtype):
        t = self.physical.get(name)
        compatible = t is not None and (t.shape == shape or shape[0] == 1 and t.shape == shape[1:])
        _require(compatible and t.type == dtype, f"invalid tensor {name}, expected {shape} type {dtype}")
        self._consumed.add(name)
        return t

    def _words(self, name):
        t = self.physical[name]
        return np.frombuffer(self.mm, dtype="<u2", count=t.nbytes // 2, offset=t.offset)

    def _floats(self, name):
        t = self.physical[name]
        return np.frombuffer(self.mm, dtype="<f4", count=t.nbytes // 4, offset=t.offset).reshape(t.shape)

    def _physical_projection(self, prefix, shape, *, rotated, domains=None):
        name = prefix + ".weight"
        core = self.physical.get(name)
        _require(core is not None and core.type in _BITS, f"missing packed projection {name}")
        self._tensor(name, shape, core.type)
        n, k = shape
        key = "shifter.projection." + name + ".rows"
        widths = self.kv.get(key, [n])
        _require(isinstance(widths, list) and 1 <= len(widths) <= 3 and
                 all(type(n) is int and n > 0 for n in widths) and sum(widths) == n,
                 f"invalid projection domains for {name}")
        if key in self.kv:
            self._domain_keys.add(key)
        if domains is not None:
            _require(tuple(widths) == domains, f"unexpected projection domains for {name}")
        sign_name = prefix + ".h512_signs"
        _require((sign_name in self.physical) == rotated, f"unexpected transform for {name}")
        _require(_BITS[core.type] == 8 or rotated, f"missing H512 transform for {name}")
        self._tensor(prefix + ".scale_in", (len(widths), k), 30)
        self._tensor(prefix + ".scale_out", (n,), 30)
        if rotated:
            _require(k % 512 == 0, f"H512 width does not divide {name}")
            self._tensor(sign_name, (len(widths), k), 30)
        projection = Projection(prefix, tuple(widths), k, _BITS[core.type], rotated)
        return projection

    def _part(self, projection, domain=0, rows=None):
        width = projection.rows[domain]
        begin = sum(projection.rows[:domain])
        if rows is None:
            return Part(projection, domain, width, slice(begin, begin + width))
        if isinstance(rows, slice):
            return Part(projection, domain, rows.stop - rows.start,
                        slice(begin + rows.start, begin + rows.stop))
        return Part(projection, domain, len(rows), begin + rows)

    def _packed_rows(self, part, bits):
        p = part.projection
        t = self.physical[p.prefix + ".weight"]
        matrix = np.ndarray((sum(p.rows), t.nbytes // sum(p.rows)), dtype="u1",
                            buffer=self.mm, offset=t.offset)
        return _change_width(matrix[part.rows], p.bits, bits)

    def _bank(self, bindings, parts, *, bits=None):
        _require(len(bindings) == len(parts), "invalid projection bank")
        n = sum(p.count for p in parts)
        k = parts[0].projection.width
        rotated = parts[0].projection.signed_h512
        _require(all(p.projection.width == k and p.projection.signed_h512 == rotated for p in parts),
                 "incompatible projection bank operands")
        _require(n % 128 == 0 and k % 512 == 0 and all(p.count % 128 == 0 for p in parts),
                 f"unsupported native panel geometry for {bindings[0]}")
        bits = bits or parts[0].projection.bits
        _require(all(p.projection.bits == bits or (p.projection.bits, bits) == (5, 4) for p in parts),
                 f"incompatible packed types for {bindings[0]}")
        path = bindings[0]
        prefix = path + ":"
        row_bytes = k if bits == 8 else k // 32 * (4 * bits + 1)

        def codes():
            return b"".join(self._packed_rows(p, bits).tobytes() for p in parts)

        core = self._entry(prefix + "codes", n * row_bytes, codes)
        if bits != 8 and all(p.projection.bits == bits for p in parts):
            self._extents[core] = self._packed_extents(parts, row_bytes, k // 32)

        def input_scales():
            values = np.stack([self._words(p.projection.prefix + ".scale_in").reshape(-1, k)[p.domain]
                               for p in parts])
            _require(not np.any((values & 0x7F80) == 0x7F80), f"nonfinite input scale for {path}")
            return values.tobytes()

        def output_scales():
            values = np.concatenate([self._words(p.projection.prefix + ".scale_out")[p.rows] for p in parts])
            _require(not np.any((values & 0x7F80) == 0x7F80), f"nonfinite output scale for {path}")
            return values.tobytes()

        input_scale = self._entry(prefix + "scale_in", 2 * len(parts) * k, input_scales)
        output_scale = self._entry(prefix + "scale_out", 2 * n, output_scales)
        self.companions.update((input_scale, output_scale))
        codec = (H512_INT8_CODEC if rotated else "int8-channel-v1") if bits == 8 else f"sq{bits}-g8-a1s1-v1"
        record = dict(name=path, core=core, shape=[n, k], codec=codec, input_scale=input_scale,
                      output_scale=output_scale, input_scale_segments=[])
        if rotated:
            def signs():
                rows = [self._words(p.projection.prefix + ".h512_signs").reshape(-1, k)[p.domain] for p in parts]
                first = rows[0]
                _require(np.all((first == 0x3F80) | (first == 0xBF80)) and
                         all(np.array_equal(row, first) for row in rows[1:]),
                         f"incompatible H512 signs within {path}")
                return first.tobytes()

            record.update(signs=self._entry(prefix + "signs", 2 * k, signs), rotation=ROTATION)
            self.companions.add(record["signs"])

        row_start = 0
        for index, (role, part) in enumerate(zip(bindings, parts, strict=True)):
            end = row_start + part.count
            self._parameters[role] = ({"tensor": path} if len(parts) == 1 else
                                      {"parts": [{"tensor": path, "range": [row_start * k, end * k]}]})
            record["input_scale_segments"].append(dict(begin=row_start, end=end, scale_index=index))
            row_start = end
        self._weights.append(record)

    def _control(self, role, name, source_shape, *, shape=None, transform=None, float_output=False):
        self._tensor(name, source_shape, 0)
        shape = shape or source_shape

        def convert():
            data = self._floats(name)
            if transform:
                data = transform(data)
            _require(data.shape == shape and np.all(np.isfinite(data)), f"invalid control tensor {name}")
            return (np.asarray(data, dtype="<f4") if float_output else _bf16(data)).tobytes()

        core = self._entry(role + ":value", prod(shape) * (4 if float_output else 2), convert)
        self._weights.append(dict(name=role, core=core, codec="fp32" if float_output else "bf16", shape=list(shape)))
        self._parameters[role] = {"tensor": role}

    def _use(self, role, activation, policy="a8"):
        self._uses.append(dict(parameter=role, input=activation, activation_policy=policy, auxiliaries={}))

    def _config(self):
        def scalar(key):
            value = self.kv.get("qwen35." + key)
            _require(type(value) is int and value > 0, f"invalid Qwen metadata {key}")
            return value

        layers = scalar("block_count")
        depth = self.kv.get("qwen35.nextn_predict_layers", 0)
        recurrent = self.kv.get("qwen35.attention.recurrent_layers")
        _require(type(depth) is int and depth in (0, 1) and layers > depth and isinstance(recurrent, list)
                 and len(recurrent) == layers and all(type(layer) is bool for layer in recurrent)
                 and (not depth or not recurrent[-1]), "invalid text and NextN block metadata")
        heads, kv = scalar("attention.head_count"), scalar("attention.head_count_kv")
        hd = scalar("attention.key_length")
        _require(scalar("attention.value_length") == hd, "asymmetric attention head dimensions")
        rot = scalar("rope.dimension_count")
        sections = self.kv.get("qwen35.rope.dimension_sections")
        _require(isinstance(sections, list) and len(sections) == 4 and sections[-1] == 0
                 and all(type(i) is int and i >= 0 for i in sections) and sum(sections) * 2 == rot
                 and rot <= hd, "unsupported Qwen RoPE sections")
        nk, nv = scalar("ssm.group_count"), scalar("ssm.time_step_rank")
        inner = scalar("ssm.inner_size")
        _require(nv % nk == 0 and inner % nv == 0, "invalid GDN value head geometry")
        theta = self.kv.get("qwen35.rope.freq_base")
        eps = self.kv.get("qwen35.attention.layer_norm_rms_epsilon")
        _require(all(type(value) in (float, int) and np.isfinite(value) and value > 0
                     for value in (theta, eps)), "invalid Qwen numerical metadata")
        tokens = self.kv.get("tokenizer.ggml.tokens")
        _require(isinstance(tokens, list) and tokens and len(tokens) % 128 == 0, "invalid Qwen vocabulary")
        return dict(
            architectures=["Qwen3_5ForCausalLM"], model_type="qwen3_5_text",
            hidden_size=scalar("embedding_length"), intermediate_size=scalar("feed_forward_length"),
            num_hidden_layers=layers-depth, vocab_size=len(tokens), tie_word_embeddings=False,
            max_position_embeddings=scalar("context_length"), rms_norm_eps=eps,
            layer_types=["linear_attention" if flag else "full_attention" for flag in recurrent[:layers-depth]],
            head_dim=hd, num_attention_heads=heads, num_key_value_heads=kv,
            rope_parameters=dict(rope_theta=theta, partial_rotary_factor=rot/hd, mrope_section=sections[:3]),
            linear_key_head_dim=scalar("ssm.state_size"), linear_num_key_heads=nk,
            linear_num_value_heads=nv, linear_value_head_dim=inner//nv,
            linear_conv_kernel_dim=scalar("ssm.conv_kernel"),
        ), bool(depth)

    def _tokenizer(self):
        tokens = self.kv["tokenizer.ggml.tokens"]
        types = self.kv.get("tokenizer.ggml.token_type")
        merges = self.kv.get("tokenizer.ggml.merges")
        _require(self.kv.get("tokenizer.ggml.model") == "gpt2" and self.kv.get("tokenizer.ggml.pre") == "qwen35"
                 and isinstance(types, list) and len(types) == len(tokens)
                 and all(kind in (1, 3, 4, 5) for kind in types)
                 and isinstance(merges, list) and all(isinstance(merge, str) for merge in merges)
                 and all(isinstance(token, str) for token in tokens), "unsupported Qwen tokenizer encoding")
        added = [dict(id=i, content=token, single_word=False, lstrip=False, rstrip=False,
                      normalized=False, special=kind == 3)
                 for i, (token, kind) in enumerate(zip(tokens, types, strict=True)) if kind in (3, 4)]
        vocab = {token: i for i, token in enumerate(tokens) if types[i] == 1}
        _require(len(vocab) == types.count(1), "duplicate Qwen vocabulary entry")
        byte_level = dict(type="ByteLevel", add_prefix_space=False, use_regex=False, trim_offsets=False)
        tokenizer = dict(
            normalizer={"type": "NFC"} if self.kv.get("tokenizer.ggml.normalizer.nfc", False) else None,
            pre_tokenizer=dict(type="Sequence", pretokenizers=[
                dict(type="Split", pattern={"Regex": _SPLIT}, behavior="Isolated", invert=False), byte_level]),
            decoder=byte_level, post_processor=byte_level, added_tokens=added,
            model=dict(type="BPE", vocab=vocab, merges=merges, ignore_merges=False, byte_fallback=False),
        )
        eos = self.kv.get("tokenizer.ggml.eos_token_id")
        pad = self.kv.get("tokenizer.ggml.padding_token_id")
        _require(all(type(i) is int and 0 <= i < len(tokens) for i in (eos, pad)), "invalid EOS or padding ID")
        template = self.kv.get("tokenizer.chat_template", "")
        _require(isinstance(template, str), "invalid chat template")
        return {"tokenizer.json": _json(tokenizer),
                "tokenizer_config.json": _json(dict(eos_token=tokens[eos], pad_token=tokens[pad])),
                "generation_config.json": _json(dict(eos_token_id=list(dict.fromkeys(
                    [eos, pad] if tokens[pad] == "<|endoftext|>" else [eos])))),
                "chat_template.jinja": template.encode("utf-8")}

    def _normalize(self):
        self._parameters, self._weights, self._uses = {}, [], []
        config, mtp = self._config()
        self._config_data = config
        tokenizer_resources = self._tokenizer()
        components = {"text": {"config": config, "resources": {}}}
        for name, value in tokenizer_resources.items():
            key = "text/resources/" + name
            if value:
                core = self._entry(key, len(value), lambda data=value: data)
                self._weights.append(dict(name=key, core=core, shape=[len(value)], codec="resource"))
                components["text"]["resources"][name] = key
        hidden, vocab = config["hidden_size"], config["vocab_size"]
        for name, role in (("token_embd", "token_embedding"), ("output", "output_head")):
            parameter = "text/" + role
            if self.flat_int8:
                core = self._tensor(name + ".weight", (vocab, hidden), 30)
                payload = self._entry(parameter + ":value", core.nbytes,
                                      lambda t=core: self.mm[t.offset:t.offset + t.nbytes])
                self._weights.append(dict(name=parameter, core=payload, codec="bf16",
                                          shape=[vocab, hidden]))
                self._parameters[parameter] = {"tensor": parameter}
            else:
                tensor = self._physical_projection(name, (vocab, hidden), rotated=False, domains=(vocab,))
                self._bank([parameter], [self._part(tensor)], bits=8)
        self._control("text/final_norm", "output_norm.weight", (hidden,), transform=lambda x: x - 1)
        head_policy = "a16" if self.flat_int8 else "a8"
        self._use("text/output_head", "text/final_hidden", head_policy)
        for index, kind in enumerate(config["layer_types"]):
            self._layer(index, kind)
        if mtp:
            components["mtp"] = dict(target="text", resources={}, config={"architectures": ["Qwen3_5MTP"]})
            self._layer(config["num_hidden_layers"], "full_attention", draft=True)
            stem = self._physical_projection(f"blk.{config['num_hidden_layers']}.nextn.eh_proj",
                                             (hidden, 2 * hidden), rotated=True, domains=(hidden,))
            self._bank(["mtp/input_projection"], [self._part(stem)], bits=8)
            self._use("mtp/input_projection", "mtp/stem_input", "a16")
            self._use("text/output_head", "mtp/final_hidden", head_policy)
            for role, suffix in (("embedding_norm", "enorm"), ("hidden_norm", "hnorm"), ("final_norm", "shared_head_norm")):
                self._control("mtp/" + role, f"blk.{config['num_hidden_layers']}.nextn.{suffix}.weight",
                              (hidden,), transform=lambda x: x - 1)
        _require(self.physical.keys() == self._consumed,
                 f"unbound physical tensors: {sorted(self.physical.keys() - self._consumed)[:5]}")
        declared = {name for name in self.kv if name.startswith("shifter.projection.")}
        _require(declared == self._domain_keys, "unbound projection domain metadata")
        normalized = dict(
            name=self.kv.get("general.name", "Qwen SQ"), preset="INT8-H512" if self.flat_int8 else "SQ",
            contract=dict(format_version=VERSION,
                          execution_profile="flat-a8-h512-ggml" if self.flat_int8 else "sq-protected-a8-ggml",
                          required_features=[] if self.flat_int8 else ["protected-a8"]),
            model_metadata=dict(source_file=fingerprint_file(self.f)), model_components=components,
            parameters=self._parameters, weights=self._weights, projection_uses=self._uses,
        )
        proposal = read_mtp_proposal(self.kv, has_nextn=mtp)
        if proposal is not None:
            normalized["mtp_proposal"] = proposal
        return normalized

    def _layer(self, index, kind, *, draft=False):
        conf = self._config_data
        h = conf["hidden_size"]
        role = "mtp/layers/0/" if draft else f"text/layers/{index}/"
        stem = f"blk.{index}."
        policy = "a16" if draft else "a8"

        def control(parameter, suffix, source_shape, **options):
            self._control(role + parameter, stem + suffix, source_shape, **options)

        def projection(suffix, shape, domains=None):
            return self._physical_projection(stem + suffix, shape, rotated=True, domains=domains)

        def bank(labels, parts, input_name, *, bits=None):
            parameters = [role + name for name in labels]
            self._bank(parameters, parts, bits=bits)
            for parameter in parameters:
                self._use(parameter, role + input_name, policy)

        def one(label, name, shape, input_name, permutation=None):
            tensor = projection(name, shape, (shape[0],))
            bank([label], [self._part(tensor, rows=permutation)], input_name)

        control("input_norm", "attn_norm.weight", (h,), transform=lambda x: x - 1)
        control("post_attention_norm", "post_attention_norm.weight", (h,), transform=lambda x: x - 1)
        ff = conf["intermediate_size"]
        gate, up = (projection("ffn_" + name, (ff, h), (ff,)) for name in ("gate", "up"))
        bank(["mlp/gate", "mlp/up"], [self._part(gate), self._part(up)],
             "ffn_input")
        one("mlp/down", "ffn_down", (h, ff), "mlp/product")

        if kind == "full_attention":
            hd = conf["head_dim"]
            q, k = conf["num_attention_heads"] * hd, conf["num_key_value_heads"] * hd
            interleaved = draft or self.flat_int8
            qg = projection("attn_q", (2 * q, h), (2 * q,) if interleaved else (q, q))
            key, value = (projection("attn_" + name, (k, h), (k,)) for name in ("k", "v"))
            if interleaved:
                order = np.arange(2 * q).reshape(-1, 2, hd)
                qpart = self._part(qg, rows=order[:, 0, :].ravel())
                gpart = self._part(qg, rows=order[:, 1, :].ravel())
                bank(["attention/query", "attention/key", "attention/gate", "attention/value"],
                     [qpart, self._part(key), gpart, self._part(value)], "mixer_input", bits=8)
            else:
                bank(["attention/query", "attention/key"],
                     [self._part(qg, 0), self._part(key)], "mixer_input", bits=key.bits)
                bank(["attention/gate", "attention/value"],
                     [self._part(qg, 1), self._part(value)], "mixer_input", bits=value.bits)
            one("attention/output", "attn_output", (h, q), "attention/gated_output")
            for name in ("q", "k"):
                label = "query_norm" if name == "q" else "key_norm"
                control("attention/" + label, f"attn_{name}_norm.weight", (hd,), transform=lambda x: x - 1)
            return

        nk, nv = conf["linear_num_key_heads"], conf["linear_num_value_heads"]
        kd, vd = conf["linear_key_head_dim"], conf["linear_value_head_dim"]
        k, v = nk * kd, nv * vd
        # GGML stores value heads tiled by value group, while Shifter's native
        # GDN kernels use the checkpoint's grouped ordering.
        head_order = np.argsort(np.arange(nv).reshape(nk, -1).T.ravel())
        channels = (head_order[:, None] * vd + np.arange(vd)).ravel()
        qkv = projection("attn_qkv", (2*k+v, h), (k, k, v))
        z = projection("attn_gate", (v, h), (v,))
        # The fused SQ5 bank widens the SQ4 Q and K domains
        # tensor. Recover their original signed width with a range check.
        qk = [self._part(qkv, 0), self._part(qkv, 1)]
        vz = [self._part(qkv, 2, channels), self._part(z, rows=channels)]
        if self.flat_int8:
            bank(["gdn/query", "gdn/key", "gdn/value", "gdn/z"], qk + vz, "mixer_input", bits=8)
        else:
            bank(["gdn/query", "gdn/key"], qk, "mixer_input", bits=4)
            bank(["gdn/value", "gdn/z"], vz, "mixer_input", bits=z.bits)
        one("gdn/output", "ssm_out", (h, v), "gdn/gated_output")
        for label, suffix in (("a_projection", "ssm_alpha.weight"), ("b_projection", "ssm_beta.weight")):
            control("gdn/" + label, suffix, (nv, h), transform=lambda x: x[head_order])
            self._use(role + "gdn/" + label, role + "mixer_input", "a16")
        control("gdn/norm", "ssm_norm.weight", (vd,))
        conv = conf["linear_conv_kernel_dim"]
        qkv_order = np.r_[np.arange(2*k), 2*k + channels]
        control("gdn/convolution", "ssm_conv1d.weight", (2*k+v, conv), shape=(conv, 2*k+v),
                transform=lambda x: x[qkv_order].T)

        def a_log(x):
            _require(np.all(x < 0), "GDN state transition must be negative")
            magnitude = -x[head_order]
            decoded = np.log(magnitude)
            # The converter writes -exp(A_log) as F32. Recover a BF16-origin
            # log exactly when it round-trips to the stored F32 transition.
            candidate = (_bf16(decoded).astype("<u4") << 16).view("<f4")
            return np.where(np.exp(candidate) == magnitude, candidate, decoded)

        control("gdn/a_log", "ssm_a", (nv,), transform=a_log, float_output=True)
        control("gdn/dt_bias", "ssm_dt.bias", (nv,), transform=lambda x: x[head_order], float_output=True)
