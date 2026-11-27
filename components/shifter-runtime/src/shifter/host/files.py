"""Portable byte-oriented file operations and optional host optimizations."""

import errno
import mmap
import os
import struct
import sys
from threading import Lock

if sys.platform == "linux":
    import fcntl

    _clone_fallback = {errno.EXDEV, errno.EINVAL, errno.ENOTTY, errno.EOPNOTSUPP, errno.ENOSYS}

_seek_lock = Lock()
_page_bytes = mmap.PAGESIZE


def open_readonly(path):
    return os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))


def _at_offset(fd, offset, operation, argument):
    # A seek-based fallback must preserve the caller's cursor, including on
    # duplicated descriptors. All positional fallback calls share this lock.
    with _seek_lock:
        current = os.lseek(fd, 0, os.SEEK_CUR)
        try:
            os.lseek(fd, offset, os.SEEK_SET)
            return operation(fd, argument)
        finally:
            os.lseek(fd, current, os.SEEK_SET)


def read_at(fd, count, offset):
    read = getattr(os, "pread", None)
    return read(fd, count, offset) if read else _at_offset(fd, offset, os.read, count)


def write_at(fd, data, offset):
    write = getattr(os, "pwrite", None)
    return write(fd, data, offset) if write else _at_offset(fd, offset, os.write, data)


def write_all_at(fd, data, offset):
    data = memoryview(data).cast("B")
    while data:
        written = write_at(fd, data, offset)
        if written <= 0:
            raise OSError(f"short write at file offset {offset}")
        data = data[written:]
        offset += written


def sync_data(fd):
    getattr(os, "fdatasync", os.fsync)(fd)


def discard_cached_pages(fd, offset=0, count=None):
    advise = getattr(os, "posix_fadvise", None)
    hint = getattr(os, "POSIX_FADV_DONTNEED", None)
    if advise is None or hint is None or count == 0:
        return
    if count is None:
        advise(fd, 0, 0, hint)
    elif count > 0:
        begin = offset // _page_bytes * _page_bytes
        end = (offset + count + _page_bytes - 1) // _page_bytes * _page_bytes
        advise(fd, begin, end - begin, hint)


def try_clone_extent(source, target, start, dest, count):
    if sys.platform != "linux":
        return False
    # Linux FICLONERANGE (struct file_clone_range).
    try:
        fcntl.ioctl(target, 0x4020940D, struct.pack("=qQQQ", source, start, count, dest))
    except OSError as error:
        if error.errno not in _clone_fallback:
            raise
        return False
    return True
