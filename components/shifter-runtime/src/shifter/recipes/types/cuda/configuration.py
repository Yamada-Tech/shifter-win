"""Settings shared by recipes using the native CUDA execution adapter."""


def native_speculation_settings(profile):
    spec = profile.get("speculative", {})
    if unknown := spec.keys() - {"method", "max_tokens", "mtp_draft_head", "mtp_draft_arithmetic"}:
        raise ValueError("unsupported native speculative settings: " + ", ".join(sorted(unknown)))
    method = spec.get("method", "mtp")
    if method in (None, "none") and any(
        spec.get(name) is not None for name in ("max_tokens", "mtp_draft_head", "mtp_draft_arithmetic")
    ):
        raise ValueError("speculative decoding settings require an enabled method")
    if any(profile.get("recurrent_checkpoints", {}).values()):
        raise ValueError("native CUDA serving does not expose recurrent state snapshots")
    return {**spec, "method": method}
