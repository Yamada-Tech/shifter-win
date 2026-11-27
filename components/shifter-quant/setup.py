# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import os
import shutil
import subprocess
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class NativeBuild(build_ext):
    def build_extension(self, ext):
        root = Path(__file__).parent.resolve()
        build = Path(self.build_temp).resolve() / "native"
        destination = Path(self.get_ext_fullpath(ext.name)).resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        args = [
            "cmake",
            "-S",
            str(root),
            "-B",
            str(build),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DBUILD_SHARED_LIBS=ON",
            "-DBUILD_TESTING=OFF",
            "-DSHIFTER_QUANT_BUILD_EXAMPLES=OFF",
        ]
        cuda = os.environ.get("SHIFTER_QUANT_CUDA") == "1"
        args += ["-DSHIFTER_QUANT_ENABLE_CUDA=" + ("ON" if cuda else "OFF")]
        args.append("-DSHIFTER_QUANT_PYTHON_WHEEL=ON")
        if "SHIFTER_QUANT_CUDA_ARCHITECTURES" in os.environ:
            args += [
                "-DCMAKE_CUDA_ARCHITECTURES="
                + os.environ["SHIFTER_QUANT_CUDA_ARCHITECTURES"]
            ]
        args += [
            "-DSHIFTER_QUANT_ENABLE_E0M3="
            + ("OFF" if os.environ.get("SHIFTER_QUANT_E0M3") == "0" else "ON")
        ]
        subprocess.run(args, check=True)
        subprocess.run(["cmake", "--build", str(build), "--config", "Release", "--parallel", "2"], check=True)
        library = Path((build / "shifter_quant_library-Release.txt").read_text().strip())
        shutil.copy2(library, destination)
        shutil.copytree(
            root / "include" / "shifter_quant",
            destination.parent / "include" / "shifter_quant",
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        e0 = build / "libshifter_quant_e0m3.so"
        destination_module = destination.parent / e0.name
        if destination_module.exists():
            destination_module.unlink()
        features = (build / "shifter_quant_features.txt").read_text().splitlines()
        if cuda and "e0m3=ON" in features and e0.exists():
            shutil.copy2(e0, destination.parent / e0.name)


setup(
    ext_modules=[Extension("shifter_quant._shifter_quant", sources=[])],
    cmdclass={"build_ext": NativeBuild},
)
