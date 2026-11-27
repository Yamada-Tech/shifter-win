import os
import socket

from shifter.host import files, sockets
from shifter.weights.adapters.native_artifact.copy_extent import copy_extent


def test_positioned_io_without_native_positioned_calls(tmp_path, monkeypatch):
    monkeypatch.delattr(os, "pread", raising=False)
    monkeypatch.delattr(os, "pwrite", raising=False)
    monkeypatch.delattr(os, "posix_fadvise", raising=False)
    monkeypatch.delattr(os, "fdatasync", raising=False)
    source = tmp_path / "source"
    source.write_bytes(b"abcdef")
    with (tmp_path / "destination").open("w+b", buffering=0) as target:
        fd = files.open_readonly(source)
        try:
            os.lseek(fd, 2, os.SEEK_SET)
            files.write_all_at(target.fileno(), b"123456", 0)
            target.seek(1)
            copy_extent(fd, target.fileno(), 1, 2, 4)
            files.sync_data(target.fileno())
            files.discard_cached_pages(fd)
            assert os.lseek(fd, 0, os.SEEK_CUR) == 2
            assert target.tell() == 1
            assert files.read_at(target.fileno(), 6, 0) == b"12bcde"
        finally:
            os.close(fd)


def test_socket_peek_without_msg_dontwait(monkeypatch):
    monkeypatch.delattr(socket, "MSG_DONTWAIT", raising=False)
    left, right = socket.socketpair()
    with left, right:
        assert not sockets.peer_disconnected(left, 0)
        right.sendall(b"x")
        assert not sockets.peer_disconnected(left, .1)
        assert left.recv(1) == b"x"
        right.close()
        assert sockets.peer_disconnected(left, .1)
