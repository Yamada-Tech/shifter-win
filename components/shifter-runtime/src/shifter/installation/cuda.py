"""Resolve a standard CUDA toolkit view for runtime kernel preparation."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import tempfile


def _usable(root: Path) -> bool:
    return (any((root / "bin" / name).is_file() for name in ("nvcc", "nvcc.exe")) and (root / "include").is_dir()
            and ((root / "lib64").is_dir() or (root / "lib").is_dir()))


def _packaged_toolkits():
    spec = importlib.util.find_spec("nvidia")
    if spec is None or spec.submodule_search_locations is None:
        return
    for namespace in spec.submodule_search_locations:
        root = Path(namespace)
        for candidate in sorted(root.glob("cu*"), reverse=True):
            if _usable(candidate):
                yield candidate


def _standard_view(source: Path, cache: Path) -> Path:
    """Expose pip's ``lib`` toolkit directory through CUDA's ``lib64`` ABI."""
    if (source / "lib64").is_dir() or (source / "lib/x64").is_dir():
        return source
    view = cache / source.name
    view.mkdir(parents=True, exist_ok=True)
    for name, target in (("include", source / "include"),
                         ("nvvm", source / "nvvm")):
        link = view / name
        if target.exists() and not link.exists():
            link.symlink_to(target, target_is_directory=True)
    # Keep ``bin`` as a real directory. nvcc derives its toolkit root from
    # ``argv[0]/..``; a directory symlink would point that lookup back into the
    # wheel payload instead of this standard view.
    binaries = view / "bin"
    binaries.mkdir(exist_ok=True)
    for target in (source / "bin").iterdir():
        link = binaries / target.name
        if not link.exists():
            link.symlink_to(target, target_is_directory=target.is_dir())
    libraries = view / "lib64"
    libraries.mkdir(exist_ok=True)
    for target in (source / "lib").iterdir():
        link = libraries / target.name
        if not link.exists():
            link.symlink_to(target)
        # NVIDIA's toolkit wheel may only ship an ABI-versioned shared object,
        # while CMake and ``-l`` expect the development name.
        if ".so." in target.name:
            development = libraries / (target.name.split(".so.", 1)[0] + ".so")
            if not development.exists():
                development.symlink_to(target)
    return view


def ensure_cuda_toolkit_layout(cache: str | Path | None = None) -> Path | None:
    """Set ``CUDA_HOME`` when a pip-installed NVIDIA toolkit needs a view.

    System installations and an explicit user setting always win.  The helper
    only handles NVIDIA's official ``nvidia-cu*`` wheel layout, whose library
    directory is named ``lib`` while some CUDA tooling expects ``lib64``.  The
    view contains symlinks and no copied toolkit payload.
    """
    configured = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if configured and _usable(Path(configured)):
        root = Path(configured)
    else:
        source = next(_packaged_toolkits(), None)
        if source is None:
            return None
        if cache is None:
            base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
            cache = base / "shifter-runtime" / "cuda-toolkit"
        try:
            root = _standard_view(source, Path(cache))
        except OSError:
            fallback = (Path(tempfile.gettempdir()) /
                        f"shifter-{getattr(os, 'getuid', lambda: 'user')()}" / "cuda-toolkit")
            root = _standard_view(source, fallback)
        os.environ["CUDA_HOME"] = str(root)
    return root


def shared_library_names(stem):
    """Prefer this host's library suffix without restricting recipe scope."""
    suffixes=('.dll','.so','.dylib') if os.name=='nt' else ('.so','.dylib','.dll')
    return tuple(stem+suffix for suffix in suffixes)


def cuda_dependency_directories(path):
    """Register owned DLL search directories; callers close returned handles."""
    register=getattr(os,'add_dll_directory',None)
    if register is None:return []
    directories=[path.parent]
    for variable in ('CUDA_HOME','CUDA_PATH'):
        if os.environ.get(variable):directories.append(Path(os.environ[variable])/'bin')
    handles=[]
    try:
        for directory in dict.fromkeys(directories):
            if directory.is_dir():handles.append(register(str(directory.resolve())))
        return handles
    except BaseException:
        for handle in handles:handle.close()
        raise
