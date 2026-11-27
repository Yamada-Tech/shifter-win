"""Serialize human-readable log lines."""

from contextlib import contextmanager
import logging
import os
from threading import Lock


class Console:
    def __init__(self, stream):
        self.stream = stream
        self._lock = Lock()
        self.interactive = stream.isatty() and os.environ.get("TERM") != "dumb"
        self._progress = ""

    @property
    def progress_width(self):
        if not self.interactive:
            return None
        try:
            columns = os.get_terminal_size(self.stream.fileno()).columns or 80
        except OSError:
            columns = 80
        return max(1, columns - 1)

    def _clear_progress(self):
        if self._progress:
            self.stream.write("\r" + " " * len(self._progress) + "\r")

    def line(self, line):
        with self._lock:
            self._clear_progress()
            print(line, file=self.stream)
            self.stream.write(self._progress)
            self.stream.flush()

    def progress(self, line):
        if not self.interactive:
            self.line(line)
            return
        with self._lock:
            line = line.replace("\n", " ").replace("\r", " ")[:self.progress_width]
            if line == self._progress:
                return
            self._clear_progress()
            self._progress = line
            self.stream.write(line)
            self.stream.flush()

    def finish_progress(self, line=None, *, keep=False):
        with self._lock:
            if keep and self._progress:
                print(file=self.stream)
            else:
                self._clear_progress()
            self._progress = ""
            if line is not None:
                print(line, file=self.stream)
            self.stream.flush()


@contextmanager
def console_logging(console, level):
    class Handler(logging.Handler):
        def emit(self, record):
            console.line(self.format(record))

    logger = logging.getLogger("shifter")
    handler = Handler()
    handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    previous = logger.level, logger.propagate
    hub = logging.getLogger("huggingface_hub")
    hub_level = hub.level
    # Hub retry messages can contain signed download URLs.
    hub.setLevel(logging.CRITICAL)
    logger.setLevel(level.upper())
    logger.propagate = False
    logger.addHandler(handler)
    try:
        yield
    finally:
        hub.setLevel(hub_level)
        logger.removeHandler(handler)
        logger.setLevel(previous[0])
        logger.propagate = previous[1]
