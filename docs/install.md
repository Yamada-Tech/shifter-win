# Install Shifter

## Install a published release

In your active Python environment:

```sh
pip install shifter-launcher
shifter serve hif1000/Qwen3.8-27B-SQ4-GGUF
```

The launcher runs on Python 3.11 or newer. On first serve, it downloads
the combined CUDA runtime from GitHub Releases and installs it into a managed
Python 3.12 environment. Use `shifter init` to initialize it in advance.

From a checkout, use `pip install ./components/shifter-launcher` to install the
launcher without compiling CUDA.

## Install the runtime wheel directly

Download the Linux x86-64 runtime wheel from GitHub Releases and install it in
a compatible Python 3.12 environment. The runtime wheel provides the
`shifter-runtime` command.

```sh
pip install ./shifter_runtime-0.1.0-cp312-cp312-manylinux_2_35_x86_64.whl
shifter-runtime serve hif1000/Qwen3.8-27B-SQ4-GGUF
```

## Build from source on Linux CUDA

From the repository root, in the Python environment where you want to run
Shifter:

```sh
python -m pip install .
shifter --version
```

The source build packages the launcher, engine, and Quant together. The
`shifter` command uses that engine in your active Python environment. The
`shifter-runtime` command calls the engine directly.
For your first inference request, see the [README quickstart](../README.md#quickstart).

| Requirement | Supported configuration |
|---|---|
| Host | Linux x86-64 or AArch64 |
| Python | 3.10 or later |
| Build tools | C and C++20 compilers, CMake 3.28 or later, CUDA Toolkit 13.2 or later in the 13.x series |
| GPU | NVIDIA compute capability 8.0 or later and a driver compatible with the toolkit |

The source build uses the installed CUDA Toolkit and compiler. Pip installs
the CUDA runtime and cuBLAS for the resulting CUDA wheel. The installed
package discovers those libraries from the Python environment.

## Choose a GPU architecture

We target `80` by default and include forward-compatible PTX. Build for your
GPU to use its architecture-specific kernels.

| GPU | Value for `CMAKE_CUDA_ARCHITECTURES` |
|---|---|
| RTX 3090 or RTX A6000 | `86` |
| RTX 4090 | `89` |
| RTX 5090 | `120a` |

For the optimized RTX 5090 build:

```sh
python -m pip install . -Ccmake.define.CMAKE_CUDA_ARCHITECTURES=120a
```

Architecture suffixes follow CMake conventions.
Unsuffixed generic targets such as `86` emit a binary and PTX, while
`86-real` emits a binary only. Quote a semicolon-separated list when building
for several targets. Feature selection takes the common capabilities of the
list, so a dedicated build can enable features that a mixed-target build
leaves disabled. See the [Engine architecture notes](../components/shifter-runtime/README.md#building-from-source)
for the portable Blackwell build example.

## Install options

Pass CMake cache options to pip as `-Ccmake.define.NAME=value`.

| Option | Default | Use |
|---|---|---|
| `CMAKE_CUDA_ARCHITECTURES` | `80` for the CUDA build | Select the generated GPU code as described above. |
| `SHIFTER_BUILD_CUDA` | `ON` on supported Linux hosts, `OFF` otherwise | Use `OFF` for a host-only install. The host-only wheel omits NVIDIA runtime dependencies and CUDA serving. |
| `SHIFTER_NATIVE_CUTLASS_INCLUDE_DIR` | Unset | Point an SM8x build to a local CUTLASS 4.2.1 `include` directory. When unset, CMake fetches the pinned headers. |

For standalone component build flags, see [Engine](../components/shifter-runtime/README.md#building-from-source)
and [Quant](../components/shifter-quant/docs/development.md).

### Host-only development and testing

```sh
python -m pip install '.[test]' -Ccmake.define.SHIFTER_BUILD_CUDA=OFF
./test.sh -q
```

The `test` extra installs pytest. To test CUDA, omit the `OFF` setting on a
supported Linux host. See the [contribution guide](../CONTRIBUTING.md) for GPU
qualification and test reporting.

### Environment and build controls

| Setting | Effect |
|---|---|
| `CUDAToolkit_ROOT` or `CUDACXX` | Select a toolkit root or CUDA compiler before configuring the build. Use a new build directory after changing compilers. |
| `CC`, `CXX` | Select the C and C++ compilers for a fresh build. |
| `CMAKE_BUILD_PARALLEL_LEVEL` | Limit concurrent build jobs if compilation runs short on memory. |
| `-Ccmake.build-type=Release` | Set the wheel's CMake build type. The default is `Release`; use it for performance measurements. |
| `-Cbuild-dir=/path/to/build` | Set a separate scikit-build-core build directory for another toolkit or target. |
| `LD_LIBRARY_PATH` | Optional Linux loader override for advanced setups. Leave it unset for a normal install. Compatible libraries on this path can take precedence over the wheel's dependencies. |
| `TMPDIR` | Choose temporary storage. Set it before launching Shifter when default model preparation needs space on another filesystem. |

Use pip build isolation for a standard install. See the
[contribution guide](../CONTRIBUTING.md#checking-a-wheel) for wheel verification.

## Troubleshooting

- **CUDA configuration fails.** Check `nvcc --version` and `nvidia-smi`.
  Confirm that the toolkit meets the version requirement and that the
  installed driver can access the GPU.
- **CUTLASS download fails.** Supply the local include directory using the
  option above. A fully offline build also needs a local source for Python
  build and runtime packages.
- **The CLI is missing or imports the wrong package.** Verify the active
  environment with `python -m pip show shifter-launcher shifter-runtime`.
  Use separate environments for a launcher-only install and a source build.
- **Model loading fails.** Run `shifter inspect /path/to/model.gguf`.
  Check the artifact format and available VRAM. Lower
  `--context-size` or `--parallel` if request state exceeds available VRAM.
- **Startup runs out of disk space.** Downloads, temporary preparation, and
  the optional persistent prepared cache have separate storage requirements.
  See [serving storage settings](serving.md#model-files-and-storage).
