# Contributing to Shifter

We welcome documentation fixes, bug fixes, and test reports from your
hardware. Search existing issues and pull requests first. If you're proposing
a new backend, a model family, or a change to default behavior, open an issue
to discuss the use case and tradeoffs with us before starting implementation.

## Multi-GPU direction

Shifter is designed for inference on a single machine. Within that machine,
we plan to prioritize tensor, sequence/context, and expert parallelism.
We’ll revisit pipeline parallelism, including splitting whole layers across
GPUs, after those approaches are in place. This keeps GPU placement and
topology simpler while we build out multi-GPU support.

Please open an issue before starting work on a new parallel execution path.

## Development setup

Run these commands from the repository root in an active Python environment:

```sh
pip install '.[test]' -Ccmake.define.SHIFTER_BUILD_CUDA=OFF
./test.sh -q
```

This builds the host-only package for development and installs no NVIDIA
runtime libraries.

For CUDA development, use the [CUDA prerequisites and install instructions](docs/install.md)
and install `.[test]` with CUDA enabled. Include the GPU, toolkit, selected
recipe, and the commands and results when reporting device tests.

## Component boundaries

We split model execution and numerical operations between two components.

- [Engine](components/shifter-runtime/README.md) owns model execution, recipes,
  scheduling, and serving. It consumes Quant's SDK.
- [Quant](components/shifter-quant/docs/development.md) owns numerical formats
  and operations. Keep format identities and byte interpretations stable.
  Document API ownership, shape, and aliasing rules.

Keep component-specific tests and examples near the code they cover. Validate
changes at the component boundary and through the combined package when they
affect installation or serving. Use a separate Python environment for
standalone component installs.

## Issues and pull requests

For a bug report, include the smallest command or request that reproduces the
problem, the expected and observed behavior, and relevant logs as text. For
serving or performance issues, include the Shifter commit, GPU, driver,
toolkit, exact checkpoint revision, and serving flags. Send security reports
through [SECURITY.md](SECURITY.md).

Keep each pull request focused on one change. Explain the problem and the
behavior you changed, link the issue if there is one, and include the exact
test commands and their results. Say which relevant checks still need to run,
including any hardware you couldn't test. Update the relevant docs when you
change user-facing behavior.

### Performance and numerical changes

- **Performance.** Compare the baseline and your change on the same GPU,
  checkpoint, and workload. Record the settings, commands, warmup, and how
  many times you ran each measurement.
- **Kernels.** Compare outputs against a numerical reference using relevant
  model shapes. Include an end-to-end serving benchmark if you claim a
  serving speedup.
- **Arithmetic.** If the change affects precision or rounding, report a
  relevant quality check. For example, compare WikiText-2 KL against the
  same BF16 reference when changing model quantization.

## Checking a wheel

For a local package check, build a single wheel with `pip wheel --no-deps -w dist .`
and run `python tools/check_wheel.py --cuda dist/*.whl`. For a host-only wheel,
use the host build flag and omit `--cuda` in the check.

## Building a dual-backend development wheel

Use the same checkout, Python interpreter, and Linux toolchain for both builds.
The staged SM120a wheel supplies the optimized CUDA backend to the assembler.
For distribution, see [Preparing release wheels](#preparing-release-wheels).

```sh
python -m pip wheel --no-deps -w dist/general . \
  -Cbuild-dir=build/wheel-sm80 \
  -Ccmake.define.CMAKE_CUDA_ARCHITECTURES=80
python -m pip wheel --no-deps -w dist/blackwell . \
  -Cbuild-dir=build/wheel-sm120a \
  -Ccmake.define.CMAKE_CUDA_ARCHITECTURES=120a \
  -Ccmake.define.SHIFTER_STAGE_BLACKWELL_WHEEL=ON
python tools/combine_cuda_wheels.py dist/general/*.whl dist/blackwell/*.whl --output-dir dist/combined
python tools/check_wheel.py --blackwell dist/combined/*.whl
```

Install the combined wheel and verify that startup reports the SM120a build on
the RTX 5090 and the general build on an SM8x GPU. A process serving both GPU
families uses the general build for all of its devices.

## Preparing release wheels

Run **Build release wheels** from the release commit in GitHub Actions. The
workflow builds the general and optimized Blackwell libraries on Ubuntu 22.04
with CUDA 13.2 and GCC 12. It packages the combined Python 3.12 runtime as a
`manylinux_2_35_x86_64` wheel.

The qualification jobs require Linux CUDA runners labeled `sm8x` and
`sm120a` with Docker GPU access. Set `SHIFTER_TEST_SERVING_MODEL` to a
readable Qwen3.8-27B SQ4 MTP GGUF on both runners. Each job installs the
built wheels in a clean Ubuntu 22.04 environment, checks which CUDA path
loads, and exercises generation and streaming.

The launcher lives in `components/shifter-launcher`. The root source build
includes both commands. The GitHub runtime wheel exposes only `shifter-runtime`,
and the PyPI launcher exposes only `shifter`.

The `qualified-release` artifact contains the runtime wheel, pinned Python
archive, and runtime manifest in `github/`, and the pure Python launcher
wheel in `pypi/`. Publish the GitHub assets together under the versioned
runtime tag, verify the stable manifest URL, then publish the launcher wheel
to PyPI. Publishing is a separate manual step.

Run the launcher tests locally with Python 3.11 or newer.

```sh
PYTHONPATH=components/shifter-launcher/src python -m unittest discover -s components/shifter-launcher/tests
```
