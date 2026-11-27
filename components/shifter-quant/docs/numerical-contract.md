# Portable numerical contract

## Integer codecs

We use the descriptor `SQx-Gy-AmSn` to specify a signed `x`-bit base `q`, a shared
`m`-bit append `a` and an `n`-bit shift selector `s` per consecutive group of `y`
weights. `n` is the selector **width**, so the selected shift is `0..2^n-1`.

```text
state = a + 2^m * s
raw = (2^m * q + a) * 2^s
p = floor(raw / 2^drop_lsb_bits)
p = clamp(p, clamp_min, clamp_max)   # only when explicitly enabled
```

**SHI is the zero-shift case.** Its shared field can be signed (an additive
correction) or unsigned (an append); signedness is explicit numerical data:

```text
raw = 2^m * q + r
```

There is no separate SHI codec mechanism. It uses the same descriptor, packing,
scales and reconstruction as SQ with `shift_bits=0`. The family label does not
change the arithmetic. Signed group fields are supported only without shifts.

The supported descriptor domain is base widths 2–6, power-of-two groups 1–4096,
append widths 0–4 and shift-selector widths 0–3, with `m+n <= 7`. A descriptor
must map **every** legal base/state combination to `[-128,127]`, after its declared
reduction and optional saturation. Invalid ranges are rejected. Saturation bounds
must themselves lie in INT8. An explicit reduction is 0–24 bits. The factory's
`SHQ_AUTO_DROP` resolves to `max(0, x+m+(2^n-1)-8)` and the resolved integer is
persisted. Reduction means floor division, including for negative values; it never
keeps low bits or wraps. It is part of the format, not a dispatch optimization.

A matrix is row-major with positive dimensions `N × K`. Let `B=max(32,y)`.
`K` must be divisible by `B`; no tail padding is inferred. Each block contains:

1. `B` signed two's-complement base codes, in `B*x/8` bytes. Logical code `i`
   begins at bit `i*x`, low-order bits first, including across byte boundaries.
2. `B/y` group fields of width `m+n`, in `ceil((B/y)*(m+n)/8)` bytes.
   Signed fields use two's complement. Unused high bits of the final byte are
   zero and a reader rejects nonzero padding.

Blocks do not cross row boundaries. No scales, GPU layouts or transform matrices
are embedded in these blocks. Nominal bits per weight are `x+(m+n)/y`; byte
padding and companion storage must be counted for actual storage requirements.

### Named presets

Named presets are conveniences, not a whitelist of supported descriptors.
Their existing numerical meanings and packed bytes are preserved:

| Preset | Reconstruction | Group | Bytes/32 |
|---|---|---:|---:|
| `shi4-g8-v1` | `clamp(16*q+r,-128,127)`, signed 4-bit `r` | 8 | 18 |
| `sq4-g8-a1s1-v1` | `(2*q+a)*2^s` | 8 | 17 |
| `sq5-g8-a1s1-v1` | `(2*q+a)*2^s` | 8 | 21 |
| `sq6-g8-a1s1-v1` | `(2*q+a)*2^s` | 8 | 25 |

Further named presets include G16 A2S2 with explicit MSB-preserving reduction,
and SHI2/3/4/5/6 signed corrections. `codecs()` lists presets only. Generic
`Format` descriptors and `shq_make_codec` support the parameterized family.
Runtime selectors are immutable 64-bit values; use `shq_get_format` to inspect
one. Do not serialize a runtime selector as a format specification.

## Channel scales and geometry

`shq_matrix_view` borrows the code blocks and companion buffers. Channel scales
are exact BF16 words supplied through `uint16_t` arrays. The C numeric word value
specifies the BF16 bits; callers supply numeric words rather than encoded byte strings.
For example, `0x3f80` represents +1. Finite negative and zero scales are accepted.
NaN and infinity scales are rejected.

There are `N` output scales and `S` input-scale vectors of length `K`.
Consecutive, nonempty row segments cover `[0,N)` without gaps or overlaps. Each
segment selects one input-scale vector by index. Different output-row segments
may therefore use different input scales; they are not assumed equal.

For row `i` in a segment selecting scale vector `s`, first reconstruct:

```text
B[i,j] = FP32(FP32(p[i,j] * BF16(scale_out[i])) * BF16(scale_in[s,j]))
```

Here each BF16 value is expanded exactly to FP32 before multiplication. The CPU
reference performs the two multiplications in the stated order. This definition
reconstructs weights; it does not prescribe a device GEMM accumulation or epilogue.
Non-finite intermediate results are rejected.

## Signed normalized H512

For `K` divisible by 512, each contiguous 512-element block uses the normalized
Sylvester Hadamard matrix in natural binary order:

```text
H[i,j] = (-1)^popcount(i & j) / sqrt(512),  0 <= i,j < 512
```

A sign vector contains `K` exact BF16 +1/-1 words (`0x3f80` or `0xbf80`). Signs
are explicit numerical data, reused across rows; different blocks may contain
different signs. No random seed is needed to load or execute the transform.

Using column-vector notation with `D = diag(signs)`:

- Forward: `z = H D x` (signs, then Hadamard).
- Inverse: `x = D H z` (Hadamard, then signs).

`shq_h512_f32` applies FP32 sum/difference butterflies with increasing strides
1, 2, 4, ..., 256. Normalize once after the butterflies with the FP32 constant
`0.04419417382415922f`. Apply inverse signs after normalization. This is a
floating-point reference, not an assertion of bit-identical results for every
equivalent transform implementation. Consumers must not swap sign placement:
although H is self-inverse, the signed transform generally is not.

For original-basis weight dequantization, apply the inverse transform to each
row of `B` after the channel scaling above. Without signs, the matrix view
represents identity rotation and returns `B`. A sign pointer requires a sign
count of `K`; an identity rotation requires a null pointer and count zero.

The matching linear input transform is signs → H512 → input-channel scaling.
Its activation conversion and rounding are part of the selected compute profile,
not of the packed integer block. The reference decoder does not simulate those
activation effects.

## Numerical conformance

Packed bytes and reconstructed integer operands require exact equality. The
reference implementation is tested against fixed block fixtures and independent
scalar arithmetic over every legal base/group combination. Transform tests use
the matrix definition above, independently of the butterfly implementation.
FP32 transform tests allow absolute/relative error of `4e-5 * max(1, |expected|)`
on the bounded test inputs. This is a fixture tolerance, not a universal error
bound for arbitrary tensor magnitudes or a blanket device-kernel allowance.
