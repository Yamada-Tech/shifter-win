# Shifter for Windows

An **unofficial Windows x64 port** of [Shifter](https://github.com/yufenghuang/shifter), a local inference engine and quantization library by Yufeng Huang and contributors. This fork targets native Windows with MSVC and NVIDIA CUDA. Use the Windows package below, not the upstream Linux wheels or managed launcher.

## Run the portable build

1. Use Windows 11 x64, an NVIDIA GPU matching the release targets and a driver compatible with CUDA 13.3. Allow disk space for the extracted package and model. VRAM usage depends on the weights, context length and parallel requests.
2. Choose the binary ZIP from [Windows releases](https://github.com/Yamada-Tech/shifter-win/releases), not GitHub's source archive. If the desired version has no binary, build it below. Compare `Get-FileHash .\shifter-win-x64-0.2.0.zip -Algorithm SHA256` with the release checksum when available.
3. Extract the entire ZIP to a short writable path. Keep `shifter.exe` next to the bundled `python` directory. No separate Python or CUDA Toolkit installation is needed. Models are not included.
4. Open PowerShell in the extracted folder. Check the CLI, then substitute a compatible local GGUF for the example path:

```powershell
.\shifter.exe serve --help
.\shifter.exe serve -m .\models\model.gguf --host 127.0.0.1 --port 8000 --context-size 4096 --parallel 1
```

Once startup completes, send a request from another PowerShell window:

```powershell
$base = 'http://127.0.0.1:8000/v1'
$model = (Invoke-RestMethod ($base + '/models')).data[0].id
$request = @{ model = $model; messages = @(@{ role = 'user'; content = 'Name a planet.' }); max_tokens = 32 } | ConvertTo-Json -Depth 5
Invoke-RestMethod ($base + '/chat/completions') -Method Post -ContentType 'application/json' -Body $request
```

Stop the server with Ctrl+C. Keep the listener on loopback unless you have configured access controls. See [serving options](docs/serving.md) for profiles and API settings.

## Scope of 0.2.0

The port incorporates changes through [upstream f475311](https://github.com/yufenghuang/shifter/commit/f4753117d3f1f8a93532f54162d0e319af31258a), including Qwen4 MoE, multi-token prediction (MTP) and SQ9. These are source features, not Windows hardware qualifications. A GGUF extension alone does not establish compatibility: the architecture, tensor encodings and recipe must match. MTP requires compatible draft weights; pass `--speculative none` to disable it. See the [Qwen4 reference](components/shifter-runtime/docs/qwen4-moe-reference.md) and [Quant documentation](components/shifter-quant/README.md).

The default package targets SM 80, 86 and 89. A single-target build is narrower even though its filename is the same. Do not assume support for Hopper, Blackwell, multi-GPU serving, AMD GPUs or CPU-only inference. Upstream benchmarks and earlier builds do not establish performance for this version. If allocation fails, reduce the context length, use one request slot or choose a smaller compatible model.

## Build from source on Windows

Use a clean, short checkout of [this fork](https://github.com/Yamada-Tech/shifter-win) with Visual Studio 2022 C++ Build Tools and Windows SDK, CUDA Toolkit 13.3, CUDA-capable CMake 3.28+ (Visual Studio) and CPython 3.11 x64. Native binaries can embed absolute paths. For redistribution, build from a neutral path outside any user profile, including dependencies, and inspect the resulting archives. Run from the repository root:

```powershell
py -3.11 -m venv .venv
$py = (Resolve-Path .venv\Scripts\python.exe).Path
& $py -m pip install --upgrade pip  # pip wheel must support -C
& $py -m pip install ninja 'pybind11>=3,<4' 'scikit-build-core>=1.1.2,<2'
powershell -NoProfile -ExecutionPolicy Bypass -File tools\make_release.ps1 -Venv $py
```

CMake fetches pinned [CUTLASS 4.2.1](https://github.com/NVIDIA/cutlass/tree/v4.2.1) headers for SM8x. To reuse a local copy, set `$env:CMAKE_ARGS = '-DSHIFTER_NATIVE_CUTLASS_INCLUDE_DIR=C:/deps/cutlass/include'` before packaging. The script also needs the Python 3.11.9 embeddable archive and Python dependencies. Start with clean output directories to avoid stale files in `dist\shifter-win-x64-0.2.0.zip`. For a shorter development build, append `-Architectures 86` to target SM 86 alone.

## Verify a build

Extract the ZIP outside the checkout and repeat the CLI help check. This checks the launcher, not inference. For component tests, install the built wheel into the development environment:

```powershell
& $py -m pip install pytest (Get-Item .\dist\shifter_runtime-0.2.0-*-win_amd64.whl).FullName
& $py -m pip check
& $py -m pytest components/shifter-launcher/tests
& $py -m pytest components/shifter-quant/tests
& $py -m pytest components/shifter-runtime/tests
```

The full suites can use GPU hardware, native compiler probes and model fixtures. Some upstream tests assume Linux. Skips are not hardware validation. Test generation separately on each target GPU.

## License and attribution

Shifter is distributed under the [Apache License 2.0](LICENSE). See the [runtime NOTICE](components/shifter-runtime/NOTICE), [Quant NOTICE](components/shifter-quant/NOTICE) and [third-party notices](THIRD_PARTY_NOTICES). Bundled libraries retain their respective licenses. Model weights are distributed separately under their own terms. Windows packaging and compatibility changes are maintained by this fork, not the upstream project.
