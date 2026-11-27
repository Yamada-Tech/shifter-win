"""Resolve explicit numerical controls for eligible native CUDA operations."""

DEFAULTS = {"head_int8_activations": False, "a4_outlier_count": 0, "a4_affine": True}


def resolve_activation_controls(precision):
    values = {}
    sources = {}
    for name, default in DEFAULTS.items():
        value = precision.get(name, default)
        if type(value) is not type(default) or (name == "a4_outlier_count" and value not in (0, 8, 16, 32)):
            raise ValueError(f"invalid precision.{name}")
        values[name] = value
        sources[name] = "user specification" if name in precision else "recipe default"
    return values, sources


def resolve_projection_precision(precision, uses, *, prepare_a4_verifier=False):
    """Resolve activation controls and per-role limits before weight preparation."""
    verifier_activation = precision.get('verifier', 'auto')
    if verifier_activation not in ('auto', 'a8'):
        raise ValueError('precision.verifier must be auto or a8')
    products_mode = precision.get('signed_products', 'a8')
    if products_mode not in ('a8', 'a4'):
        raise ValueError('precision.signed_products must be a8 or a4')
    if precision.get('activations', 'auto') != 'auto':
        raise ValueError('use precision.projections to select per-projection activation limits')
    overrides = precision.get('projections', {})
    if not isinstance(overrides, dict):
        raise ValueError('precision.projections must map projection roles to a16, a8, or a4')
    limits = {'a16': 0, 'a8': 1, 'a4': 2}
    effective_limits = {}
    activation_limit_deviations = {}
    for role, mode in overrides.items():
        matching = [use for use in uses or () if use.role == role]
        if not matching:
            raise ValueError(f'unknown projection role {role}')
        if not isinstance(mode, str) or mode not in limits:
            raise ValueError(f'invalid activation limit {mode} for {role}')
        disallowed = [use for use in matching if limits[mode] > limits[use.activation_policy]]
        if disallowed:
            activation_limit_deviations[role] = {
                'requested': mode,
                'effective': tuple(dict.fromkeys(use.activation_policy for use in matching)),
                'source': 'artifact projection policy',
                'reason': 'Requested activation limit exceeds the permitted limit for this role',
            }
        else:
            effective_limits[role] = mode
    result = {
        'verifier_activation': verifier_activation,
        'signed_products_mode': products_mode,
        'projection_activation_limits': effective_limits,
    }
    if products_mode == 'a4' or (prepare_a4_verifier and 'signed_products' not in precision):
        result['signed_product_operands'] = {
            use.role: use.product_operands for use in uses or ()
            if use.product_operands and effective_limits.get(use.role, 'a4') == 'a4'
            # An empty source marks multi-product operands derived from packed
            # weights in prefill scratch. Verification reads their base view.
            and (products_mode == 'a4' or use.product_operands[0])
        }
    if activation_limit_deviations:
        result['projection_activation_limit_deviations'] = activation_limit_deviations
    return result


def resolve_proposal_arithmetic(speculation, generated_head):
    requested = speculation.get('mtp_draft_arithmetic')
    if requested is not None:
        if requested not in ('int8', 'bf16'):
            raise ValueError('MTP draft arithmetic must be int8 or bf16')
        if not generated_head:
            raise ValueError('MTP draft arithmetic requires a generated MTP proposal head')
    return (requested or 'int8') if generated_head else None
