"""Socket operations shared by the HTTP transport."""

import select
import socket


def peer_disconnected(connection, timeout):
    """Peek after readiness without consuming pipelined request bytes."""
    # On hosts without MSG_DONTWAIT the HTTP handler has already read the
    # request body, so this observer is the sole reader while it is active.
    flags = socket.MSG_PEEK | getattr(socket, "MSG_DONTWAIT", 0)
    try:
        readable, _, _ = select.select([connection], [], [], timeout)
        return bool(readable) and not connection.recv(1, flags)
    except (BlockingIOError, InterruptedError):
        return False
