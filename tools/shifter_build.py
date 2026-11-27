"""Select matching native code and runtime requirements for the combined wheel."""

from contextlib import contextmanager
from contextvars import ContextVar
import os
import platform
import sys

from scikit_build_core import build
from scikit_build_core.builder.builder import get_cmake_args_from_settings
from scikit_build_core.builder.cmake_args import iter_cmake_defines
from scikit_build_core.settings.skbuild_read_settings import SettingsReader


_cuda_wheel = ContextVar("cuda_wheel", default=False)
_cuda_option = "SHIFTER_BUILD_CUDA"

build_sdist = build.build_sdist
get_requires_for_build_sdist = build.get_requires_for_build_sdist
get_requires_for_build_wheel = build.get_requires_for_build_wheel
get_requires_for_build_editable = build.get_requires_for_build_editable


def dynamic_metadata(settings, project):
    return {"dependencies": settings["base"] + (settings["cuda"] if _cuda_wheel.get() else [])}


def dynamic_wheel(settings):
    return {"dependencies": True}


@contextmanager
def _wheel_config(config_settings, state):
    config = dict(config_settings or {})
    reader = SettingsReader.from_file("pyproject.toml", config, state=state)
    settings = reader.settings
    cuda_default = sys.platform == "linux" and platform.machine().lower() in {
        "x86_64", "amd64", "aarch64", "arm64",
    }
    value = settings.cmake.define.get(_cuda_option, cuda_default)
    for define in iter_cmake_defines(get_cmake_args_from_settings(settings, os.environ)):
        if define.name == _cuda_option:
            value = define.value
    normalized = str(value).upper()
    if normalized in {"ON", "TRUE", "YES", "Y", "1"}:
        cuda = True
    elif normalized in {"OFF", "FALSE", "NO", "N", "0", ""}:
        cuda = False
    else:
        raise ValueError(f"{_cuda_option} must be a boolean CMake option, got {value!r}")

    mode = "ON" if cuda else "OFF"
    config[f"cmake.define.{_cuda_option}"] = mode
    config["cmake.define.SHIFTER_WHEEL_CUDA"] = mode
    token = _cuda_wheel.set(cuda)
    try:
        yield config
    finally:
        _cuda_wheel.reset(token)


def prepare_metadata_for_build_wheel(metadata_directory, config_settings=None):
    with _wheel_config(config_settings, "metadata_wheel") as config:
        return build.prepare_metadata_for_build_wheel(metadata_directory, config)


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    with _wheel_config(config_settings, "wheel") as config:
        return build.build_wheel(wheel_directory, config, metadata_directory)


def prepare_metadata_for_build_editable(metadata_directory, config_settings=None):
    with _wheel_config(config_settings, "metadata_editable") as config:
        return build.prepare_metadata_for_build_editable(metadata_directory, config)


def build_editable(wheel_directory, config_settings=None, metadata_directory=None):
    with _wheel_config(config_settings, "editable") as config:
        return build.build_editable(wheel_directory, config, metadata_directory)
