# CUDA compute profiles

We use formats to describe stored numerical data and compute profiles to
describe activation conversion and product decomposition. At dispatch, we
select an implementation that preserves your requested numerical profile.

## A8 and A16

All validated SQ2–SQ6 and SHI descriptors can reconstruct INT8 operands. A8
uses those operands with per-token symmetric INT8 activations and INT32 dot
products. Input scales apply after any H512 rotation; output-channel scales apply
in the epilogue. Optional outlier protection removes up to `protection_cap`
values above 6×RMS per token, quantizes the remainder, and adds their contribution
using the original activation values. Equal magnitudes are ordered by channel.

A16 expands the same reconstructed weight operands to BF16 (SM80+) or FP16
(SM75). Activations are transformed, input-scaled, then rounded to that type.
Products accumulate in FP32, followed by the output scale. This profile differs
numerically from A8. `auto` currently means A8; applications choose their own
shape/quality dispatch policy explicitly.

## SQ2-G8A3S1 A4 with two products

For signed two-bit base `q`, unsigned three-bit append `a`, and one shift
bit `s` shared by eight weights, the integer operand is `(8*q+a)*2^s`.
Use the two-product profile with zero low-bit reduction and no saturation.
Define `u=a*2^s`, `high=q*2^s+floor(u/8)` and `low=u mod 8`. Then
`8*high+low` reproduces the operand exactly. The ranges are −4…3 and
0…7 respectively. The carry is shared across the eight weights.

The first dot multiplies `high` by per-token A4 activations. The second
multiplies `low` by independently quantized sums of the original scaled
activations in each group of eight. Each dot uses its own activation
scale, and the first also uses a factor of eight. CUDA reports this
profile as `a4_passes=(2,)`.

## SHI A4: one, two or three products

When A4 is selected and the product count is omitted, SHI2 uses 2P and
SHI3/SHI4 use 3P. SQ2-G8A3S1 uses its supported 2P mode. An explicit
eligible product count overrides the default.

The decomposition applies to SHI2, SHI3 and SHI4, across supported group sizes,
with zero shift, zero low-bit reduction and a shared correction field of zero to four bits. Signed and unsigned fields
are supported. A zero-width correction is identically zero. Unsigned four-bit
corrections use `clip(round_even(r/2),0,7)` with a factor of two in their
epilogue; other corrections use symmetric clipping without this rescaling. Formats outside that A4 decomposition domain remain
available through A8 and A16; they are not rejected by the codec.

Let `R=2^append_bits`, with a grouped representation `R*q+r`. The current A4
profile uses symmetric integer dot operands in `[-7,7]`, including its widening
implementation. Base and correction values outside that range are clipped for
this profile only; portable stored codes are retained. This is an explicitly
approximate compute policy, not the definition of integer dequantization or a
claim of equivalence to unrestricted signed `[-8,7]` arithmetic.

Each activation scale is per token and per input-scale segment. With clipping
factor `c`, ordinary A4 conversion uses `s=max(c*max(abs(z))/7,1e-30)`, then
rounds `z/s` to nearest-even and clips to `[-7,7]`. Scale and intermediate
arithmetic are FP32. The correction's scale is independent of the base scale.

| `passes` | Products | Activation preparation |
|---|---|---|
| 1 | `K` | Quantize the input to A4; omit the grouped weight correction |
| 2 | `K + K/G` | Quantize input and, independently, sums of original input values within each weight group |
| 3 | `K + 2K/G` | Additively fit grouped activation corrections, then evaluate three cross terms |

The two-product result before output-channel scaling is:

```text
R * s_a * dot(q, a4) + s_g * dot(r, group_a4)
```

For three products, `activation_append_bits` selects `A=2^bits` (default 4).
The input scale is `max(c*max(abs(z))/(7*A+A/2-1),1e-30)`. For each group,
choose `u` in `[-A/2,A/2-1]` minimizing the squared input reconstruction error,
with `a=clip(round_even((z/s-u)/A),-7,7)`. Ties choose the lowest `u`.
This is a grouped fit per invocation, with a fixed supplied clipping factor.

```text
z_hat = s * (A*a + u)
output = R*A*s*dot(q,a)
       + R*s*weight_sum_scale*dot(quantized_group_sum(q),u)
       + group_activation_scale*dot(r,quantized_group_sum(z_hat))
```

Weight group sums use a symmetric A4 quantization with one scale per output row.
The reconstructed activation group sums are independently quantized to A4 using
the supplied clipping factor. Padded groups contain zeros. The three-product
profile includes this weight-sum approximation; it does not promise to reproduce
a full-precision expansion of all cross terms. All profiles apply the original
output-channel scale once after the products.

## Implementation selection

The SM120 specialization encodes symmetric integer magnitudes for E0M3 product
instructions. It is built separately, checked during specialization and tested
at runtime before use. It supports the same one-, two- and three-product profiles
for SHI2, SHI3 and SHI4; operand base width and group size are descriptor inputs.

The fallback widens the same symmetric A4 operands to INT8, computes INT32 dot
products and applies the same scales. It preserves the profile's arithmetic;
it does not requantize activations as A8. An explicit `implementation="e0m3"`
request fails when the specialization is unavailable. `"auto"` falls back to
widening. `"int8"` forces widening for conformance testing.

Plans expose the selected implementation, activation policy and resident data
size. Workspace queries account for token tiling, chosen profile and product
count. A one-product plan does not execute correction products.

A4 static operands are prepared during plan construction and reused across calls.
For A8/A16 batches of up to four tokens, compact-weight contractions avoid full
weight expansion; common numerical profiles have vectorized unpacking, with a
general descriptor fallback. A16 conversion is fused into that contraction,
following any required H512 transform. Larger batches use the BLAS path.
`execution(tokens)` reports the implementation for a particular call shape.
