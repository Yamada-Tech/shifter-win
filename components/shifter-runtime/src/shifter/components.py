"""Public declarations for installable kernels, regions and recipes."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping


@dataclass(frozen=True)
class BuildArtifact:
    name: str
    path: Path
    sha256: str


@dataclass(frozen=True)
class Component:
    id: str
    kind: str
    source_dir: Path
    entrypoint: str
    dependencies: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    build_hook: str | None = None

    def __post_init__(self):
        if self.kind not in {"kernel", "region", "recipe"}:
            raise ValueError("component kind must be kernel, region or recipe")
        if not self.id or not self.entrypoint:
            raise ValueError("component id and entrypoint are required")


@dataclass(frozen=True)
class BuildContext:
    source_dir: Path
    build_dir: Path
    publish_dir: Path
    dependencies: Mapping[str, tuple[BuildArtifact, ...]] = field(default_factory=dict)


__all__ = ["BuildArtifact", "BuildContext", "Component"]
