"""Immutable scheduler decisions at the loaded-execution boundary."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class Operation(str, Enum):
    PREFILL = "prefill"
    DECODE = "decode"
    VERIFY = "verify"
    FINALIZE = "finalize"


@dataclass
class ResourceLease:
    """Scheduler-owned lease released only after backend completion."""

    execution_key: Any
    sequences: int
    tokens: int
    requirements: Any = None
    released: bool = False

    def release(self):
        self.released = True


@dataclass(frozen=True)
class WorkItem:
    request_id: str
    token_start: int
    token_count: int
    output: bool


@dataclass(frozen=True)
class StepPlan:
    execution: Any
    operation: Operation
    items: tuple[WorkItem, ...]
    token_count: int
    compatibility_key: Any = None
    estimate: Any = None
    lease: ResourceLease | None = None


@dataclass(frozen=True)
class WorkBatch:
    plan: StepPlan
    execution_batch: Any
    requests: tuple[Any, ...]


__all__ = ["Operation", "ResourceLease", "StepPlan", "WorkBatch", "WorkItem"]
