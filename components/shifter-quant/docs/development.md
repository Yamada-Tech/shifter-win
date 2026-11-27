# Quant development

We maintain the build and test commands in the [Quant README](../README.md).
Keep changes focused and describe the affected numerical contracts and public
behavior.

For changes to codecs or transforms, include independent fixed-value tests,
range/rounding boundaries and malformed-input cases. A round trip through the
same implementation is not sufficient evidence by itself. Preserve published
codec identities and byte interpretations.

API changes must document buffer ownership, shape requirements, aliasing,
errors and numerical behavior. Update runnable examples when their interfaces
change. Tests must also pass in a Release build; do not rely on disabled asserts.

For a bug report, include the library revision, OS, compiler/build configuration,
a minimal reproducer, expected behavior and actual behavior. Prefer small
synthetic tensors to model checkpoints or sensitive data.

Run address and undefined-behavior sanitizers for native memory or arithmetic
changes. Confirm clean installation and consumer linking when changing the build
or public interfaces. Keep documentation aligned with tested functionality.

To test builds and packaging, install `build`, `wheel`,
`setuptools>=77`, `pytest` and NumPy, then run:

```sh
python tools/check_release.py
# On a machine with a CUDA toolkit and supported GPU:
python tools/check_release.py --cuda
```

The check uses a clean temporary source copy, shared/static/sanitized builds,
installed C/C++ consumers, a source distribution and wheel, and installed-package
Python tests. Use `--keep /new/path` to retain the work directory.

The benchmark sweeps token counts while retaining one weight object and plan:

```sh
python benchmarks/linear.py --codec SHI4_G8 --activation a4 --passes 2 --tokens 1 8 128 512 2048
```

Results report one linear operation in tokens/second, including activation
preparation and epilogue. Static SHI weight preparation is measured separately;
resident and scratch bytes are distinct. These rates are not model throughput.

Use the Quant `.clang-format` for C and C++ sources.
Keep generated builds, local environments, model data and profiling output out
of version control; `.gitignore` covers the standard output locations. Small,
self-contained numerical fixtures belong under `tests/fixtures/`.
