"""Keep large offline transfers from retaining whole artifacts in the host page cache."""

from __future__ import annotations

from shifter.host.files import discard_cached_pages, sync_data

IO_CHUNK_BYTES = 8 * 1024 * 1024
WRITEBACK_BYTES = 64 * 1024 * 1024


class Writeback:
    """Bound dirty output across all open shards; release clean pages after writeback."""

    def __init__(self) -> None:
        self._bytes = 0
        self._fds: set[int] = set()

    def written(self, fd: int, count: int) -> None:
        self._fds.add(fd)
        self._bytes += count
        if self._bytes >= WRITEBACK_BYTES:
            self.flush()

    def flush(self) -> None:
        for fd in self._fds:
            sync_data(fd)
            discard_cached_pages(fd)
        self._fds.clear()
        self._bytes = 0
