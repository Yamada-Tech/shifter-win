"""Static SHI4 projection clipping validation."""

import math

STATIC_3P = "shi4-g8-3p-static-e0m3-v1"
CODEC = "pq_int4_g8_int4_bf16"
DOMAINS = {"shi4_balanced_h512_d1_v1": 1, "shi4_balanced_h512_d2_v1": 2}


def clipping_table(directory, calibration, source_sha256):
    """Validate logical binding, physical domain, and both fixed peak fractions."""
    if calibration["profile"] != STATIC_3P or calibration["source_sha256"] != source_sha256:
        raise ValueError("static 3P profile or checkpoint identity differs")
    catalog = {obj.id: obj for obj in directory.objects}
    config = directory.components["text"]["config"]
    clipping = []
    consumed = set()
    records = calibration["factors"]
    for layer in range(config["num_hidden_layers"]):
        factors = []
        for role in ("gate", "up", "down"):
            name = f"text/layers/{layer}/mlp/{role}"
            b = directory.bindings[name]
            part = b["parts"][0] if "parts" in b else b
            obj = catalog[part["object"]]
            if getattr(obj, "layout", "") not in DOMAINS:
                continue
            domain = int(role == "up")
            domains = DOMAINS[obj.layout]
            width = obj.shape[0] * obj.shape[1] // domains
            if obj.format != CODEC or (domains == 1) != (role == "down") or (
                domains == 2 and b.get("parts") != [{"object": obj.id, "range": [width * domain, width * (domain + 1)]}]
            ):
                raise ValueError(f"unsupported static 3P geometry or binding: {name}")
            row = records.get(name)
            if not row or (row["object"], row["domain"]) != (obj.id, domain):
                raise ValueError(f"missing or incorrect clipping domain: {name}")
            for key in ("base_peak_fraction", "group_sum_peak_fraction"):
                f = row[key]
                if type(f) not in (int, float) or not math.isfinite(f) or not 0 < f <= 1:
                    raise ValueError(f"invalid clipping factor: {name}/{key}")
                factors.append(f)
            consumed.add(name)
        if factors and len(factors) != 6:
            raise ValueError(f"partially covered static 3P layer {layer}")
        clipping.append(factors)
    if not consumed or consumed != records.keys():
        raise ValueError("invalid static 3P projection coverage")
    return clipping
