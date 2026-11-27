"""Normalize portable and native-exchange projection bindings without reading weights."""

from dataclasses import dataclass
from math import prod


@dataclass(frozen=True)
class ProjectionOperand:
    tensor: str
    codec: str
    layout: str | None
    shape: tuple[int, ...]
    elements: tuple[int, int]
    scale_domains: tuple[tuple[int, int, int], ...]
    transform: str
    companions: tuple[tuple[str, str], ...]
    packed_segments: tuple[tuple[int, int, str], ...] = ()


@dataclass(frozen=True)
class ProjectionUse:
    role: str
    input: str
    activation_policy: str
    operands: tuple[ProjectionOperand, ...]
    auxiliaries: tuple[tuple[str, tuple[ProjectionOperand, ...]], ...]
    static_clipping: tuple[float, ...] = ()
    product_operands: tuple[str, int, int, float] | None = None


_POLICIES = {
    'a16': 'a16', 'A16Only': 'a16',
    'a8': 'a8', 'AllowA8': 'a8',
    'a4': 'a4', 'AllowA4': 'a4',
}
_COMPANIONS = ('core', 'input_scale', 'pre_rotation_scale', 'output_scale',
               'signs', 'a4_correction_scale', 'a4_offset')
_BALANCED = {'shi4_balanced_h512_d1_v1': 1, 'shi4_balanced_h512_d2_v1': 2}


def projection_views(reader):
    metadata = reader.meta
    weights = {record['name']: record for record in metadata['weights']}
    exchange = getattr(reader, 'exchange_meta', {})
    native_storage = {item['name'] for item in exchange.get('storage', ())}
    factors = exchange.get('static_3p_clipping', {}).get('factors', {})

    def operands(binding):
        result = []
        for part in binding.get('parts', (binding,)):
            name = part.get('tensor', part.get('object'))
            weight = weights[name]
            shape = tuple(weight['shape'])
            begin, end = part.get('range', (0, prod(shape)))
            if not 0 <= begin < end <= prod(shape):
                raise ValueError(f'invalid projection slice {name} {shape} [{begin}, {end})')
            layout = weight.get('native_layout')
            companions = tuple((field, weight[field]) for field in _COMPANIONS if field in weight)
            domains = tuple((s['begin'], s['end'], s['scale_index'])
                            for s in weight.get('input_scale_segments', ()))
            rotation = weight.get('rotation', {}).get('order', 'identity')
            if layout is not None:
                prefix = name.replace('/', '.') + '.'
                suffixes = ['input_scale', 'output_scale', 'h512_signs']
                count = _BALANCED.get(layout)
                if count is not None:
                    rows = shape[0] // count
                    domains = tuple((i * rows, (i + 1) * rows, i) for i in range(count))
                    rotation = 'pre_scale_then_signs_then_hadamard_then_input_scale'
                    suffixes = ['int4_base', 'g8_int4_correction', 'h512_signs', 'output_scale']
                    suffixes += [f'{scale}.{domain}' for domain in range(count)
                                 for scale in ('input_scale', 'pre_rotation_scale')]
                companions = tuple((field, prefix + field) for field in suffixes
                                   if prefix + field in native_storage)
                if rotation == 'identity' and any(field == 'h512_signs' for field, _ in companions):
                    rotation = 'signs_then_hadamard_then_input_scale'
            if domains:
                # Bind only the domains intersecting this row slice. Domain
                # indices address the original stored scale tensor.
                width = prod(shape[1:])
                domains = tuple((max(lo, begin // width), min(hi, (end + width - 1) // width), idx)
                                for lo, hi, idx in domains
                                if hi * width > begin and lo * width < end)
            packed = tuple((segment['begin'], segment['end'], segment['encoding'])
                           for segment in weight.get('packed_segments', ()))
            result.append(ProjectionOperand(name, weight['codec'], layout, shape,
                                            (begin, end), domains, rotation, companions, packed))
        return tuple(result)

    result = []
    bindings = metadata.get('parameters', {})
    products = metadata.get('product_operands', {})
    for use in metadata.get('projection_uses', ()):
        role = use['parameter']
        try:
            bound = operands(bindings[role])
            if role in factors:
                static_clipping = (factors[role]['base_peak_fraction'],
                                   factors[role]['group_sum_peak_fraction'])
            else:
                static_clipping = tuple(
                    weights[operand.tensor]['static_clipping'][domain]
                    for operand in bound for _, _, domain in operand.scale_domains
                    if 'static_clipping' in weights[operand.tensor])
            product = products.get(role)
            product_operands = None
            if product is not None:
                from .adapters.sq.contract import resolve_product_operand
                operand, = bound
                resolved = resolve_product_operand(weights[operand.tensor], *operand.elements, product)
                core = weights[operand.tensor]['core']
                source = '' if resolved['products'] != 1 and resolved['planes'] == core else resolved['planes']
                product_operands = (source, resolved['products'], resolved['radix'], resolved['clip'])
            result.append(ProjectionUse(
                role, use['input'], _POLICIES[use['activation_policy']], bound,
                tuple((name, operands(binding))
                      for name, binding in use.get('auxiliaries', {}).items()), static_clipping, product_operands,
            ))
        except (KeyError, ValueError) as error:
            raise ValueError(f'invalid projection use {role} with {use.get("activation_policy")}: {error}') from error
    return tuple(result)
