# SPDX-License-Identifier: Apache-2.0
"""Build and verify a clean standalone release candidate without publishing it."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_PATHS = {
    "src",
    "include",
    "python",
    "cmake",
    "tests",
    "examples",
    "docs",
    "benchmarks",
    "tools",
    "CMakeLists.txt",
    "README.md",
    "LICENSE",
    "NOTICE",
    "pyproject.toml",
    "setup.py",
    "MANIFEST.in",
    ".clang-format",
    ".gitignore",
}

MODULES = {
    "__init__.py",
    "_binding.py",
    "format.py",
    "tensor.py",
    "quantization.py",
    "cuda.py",
}


def run(command, *, cwd, env=None):
    print("+", " ".join(map(str, command)), flush=True)
    subprocess.run(list(map(str, command)), cwd=cwd, env=env, check=True)


def ignore(directory, names):
    if Path(directory).resolve() == ROOT:
        return [n for n in names if n not in PUBLIC_PATHS]
    return [
        n
        for n in names
        if n.startswith(".")
        or n == "__pycache__"
        or n.startswith("build")
        or n.endswith((".egg-info", ".pyc", ".so", ".o", ".a"))
    ]


def inspect_packages(dist, cuda):
    wheels = list(dist.glob("*.whl"))
    sources = list(dist.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sources) != 1:
        raise RuntimeError("expected one wheel and one source distribution")
    with zipfile.ZipFile(wheels[0]) as archive:
        names = archive.namelist()
        modules = {
            Path(n).name
            for n in names
            if n.startswith("shifter_quant/") and n.endswith(".py")
        }
        if modules != MODULES:
            raise RuntimeError(f"unexpected package modules: {modules ^ MODULES}")
        if not any(
            n.startswith("shifter_quant/_shifter_quant") and n.endswith(".so")
            for n in names
        ):
            raise RuntimeError("missing native library")
        if not cuda and any("libshifter_quant_e0m3" in n for n in names):
            raise RuntimeError("unexpected specialization in portable build")
    with tarfile.open(sources[0]) as archive:
        names = {n.split("/", 1)[-1] for n in archive.getnames()}
        for name in (
            "CMakeLists.txt",
            "LICENSE",
            "NOTICE",
            "src/core.cpp",
            "include/shifter_quant/cuda.h",
        ):
            if name not in names:
                raise RuntimeError(f"missing source file: {name}")
    return wheels[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cuda", action="store_true", help="also build and test CUDA operations"
    )
    parser.add_argument(
        "--keep", type=Path, help="retain a fresh work directory and artifacts"
    )
    args = parser.parse_args()
    if args.keep and args.keep.resolve().is_relative_to(
        Path(__file__).resolve().parents[1]
    ):
        parser.error("--keep must be outside the source repository")
    if args.keep:
        work = args.keep.resolve()
        work.mkdir(parents=True, exist_ok=False)
        temporary = None
    else:
        temporary = tempfile.TemporaryDirectory(prefix="shifter-quant-release-")
        work = Path(temporary.name)
    try:
        source = work / "source"
        shutil.copytree(Path(__file__).resolve().parents[1], source, ignore=ignore)
        for variant in ("shared", "static", "sanitizers"):
            build, prefix = work / variant, work / (variant + "-install")
            config = ["-DBUILD_SHARED_LIBS=" + ("OFF" if variant == "static" else "ON")]
            config += [
                "-DCMAKE_BUILD_TYPE="
                + ("Debug" if variant == "sanitizers" else "Release")
            ]
            if variant == "sanitizers":
                config += ["-DSHIFTER_QUANT_SANITIZE=ON"]
            config += [
                "-DSHIFTER_QUANT_ENABLE_CUDA="
                + ("ON" if args.cuda and variant == "shared" else "OFF")
            ]
            run(["cmake", "-S", source, "-B", build, *config], cwd=work)
            run(["cmake", "--build", build, "--parallel", "2"], cwd=work)
            run(["ctest", "--test-dir", build, "--output-on-failure"], cwd=work)
            if variant != "sanitizers":
                run(["cmake", "--install", build, "--prefix", prefix], cwd=work)
                consumer = work / (variant + "-consumer")
                run(
                    [
                        "cmake",
                        "-S",
                        source / "tests/consumer",
                        "-B",
                        consumer,
                        "-DCMAKE_PREFIX_PATH=" + str(prefix),
                    ],
                    cwd=work,
                )
                run(["cmake", "--build", consumer, "--parallel", "2"], cwd=work)
                run(["ctest", "--test-dir", consumer, "--output-on-failure"], cwd=work)
        env = dict(os.environ, SHIFTER_QUANT_CUDA="1" if args.cuda else "0")
        dist = work / "dist"
        run(
            [sys.executable, "-m", "build", "--no-isolation", "--outdir", dist],
            cwd=source,
            env=env,
        )
        wheel = inspect_packages(dist, args.cuda)
        target = work / "installed"
        run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--no-deps",
                "--no-index",
                "--target",
                target,
                wheel,
            ],
            cwd=work,
        )
        env["PYTHONPATH"] = str(target) + os.pathsep + os.environ.get("PYTHONPATH", "")
        run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-p",
                "no:cacheprovider",
                source / "tests",
            ],
            cwd=work,
            env=env,
        )
        run([sys.executable, source / "examples/tensor.py"], cwd=work, env=env)
        if args.cuda:
            portable_env = dict(env, SHIFTER_QUANT_CUDA="0")
            portable_dist = work / "portable-transition"
            run(
                [
                    sys.executable,
                    "-m",
                    "build",
                    "--no-isolation",
                    "--wheel",
                    "--outdir",
                    portable_dist,
                ],
                cwd=source,
                env=portable_env,
            )
            portable_wheel = next(portable_dist.glob("*.whl"))
            with zipfile.ZipFile(portable_wheel) as archive:
                if any("libshifter_quant_e0m3" in n for n in archive.namelist()):
                    raise RuntimeError("stale specialization after build transition")
            portable_target = work / "portable-installed"
            run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "--no-deps",
                    "--no-index",
                    "--target",
                    portable_target,
                    portable_wheel,
                ],
                cwd=work,
            )
            portable_env["PYTHONPATH"] = (
                str(portable_target) + os.pathsep + os.environ.get("PYTHONPATH", "")
            )
            run(
                [
                    sys.executable,
                    "-c",
                    "from shifter_quant.cuda import available; assert not available()",
                ],
                cwd=work,
                env=portable_env,
            )
        print(
            "PASS: clean numerical library, native consumers, distributions and installed Python",
            flush=True,
        )
    finally:
        if temporary:
            temporary.cleanup()


if __name__ == "__main__":
    main()
