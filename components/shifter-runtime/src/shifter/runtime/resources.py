"""Machine-wide coordination of recipe-owned execution resources."""

from __future__ import annotations

from collections import Counter
from threading import RLock

from .planning import ResourceLease


class ResourceCoordinator:
    """Account for preparation memory and iteration-scoped execution leases.

    Recipes allocate their own device storage.  This coordinator deliberately
    does not reinterpret those allocations; it records them and ensures that a
    scheduler lease remains live until asynchronous backend work completes.
    """

    def __init__(self):
        self._lock = RLock()
        self._preparations = {}
        self._active = Counter()

    def register(self, execution):
        identity = getattr(execution, "preparation_identity", id(execution))
        inspect = getattr(execution, "memory_statistics", None)
        memory = dict(inspect()) if callable(inspect) else {}
        with self._lock:
            pool = getattr(execution, "resources", None)
            self._preparations.setdefault(identity, (memory, pool))

    def acquire(self, execution, sequences, tokens, requirements=None):
        key = getattr(execution, "preparation_identity", id(execution))
        lease = ResourceLease(
            key, int(sequences), int(tokens), dict(requirements or {})
        )
        with self._lock:
            self._active[key] += 1
        return lease

    def release(self, lease):
        if lease is None or lease.released:
            return
        with self._lock:
            self._active[lease.execution_key] -= 1
            if not self._active[lease.execution_key]:
                del self._active[lease.execution_key]
            lease.release()

    def statistics(self):
        with self._lock:
            preparations = list(self._preparations.values())
            active_leases = sum(self._active.values())
        memory = []
        for initial, pool in preparations:
            row = dict(initial)
            statistics = getattr(pool, "statistics", None)
            if callable(statistics):
                state = statistics()
                row["state_pool"] = state
                if "resource_pool" in row:
                    row["resource_pool"] = state
            memory.append(row)
        return {"preparations": len(preparations), "active_leases": active_leases, "memory": memory}


__all__ = ["ResourceCoordinator"]
