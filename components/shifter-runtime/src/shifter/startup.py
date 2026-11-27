"""Numbered progress for the foreground serving startup path."""

from contextlib import contextmanager
from contextvars import ContextVar
from threading import Event, RLock, Thread
from time import monotonic

_observer = ContextVar("startup_progress_observer", default=None)
_TERMINAL_REFRESH = .25
_LOG_REFRESH = 2


def _amount(current, total, unit):
    if unit == "bytes":
        scale, suffix = next(
            (scale, suffix) for scale, suffix in
            ((10**9, "GB"), (10**6, "MB"), (10**3, "KB"), (1, "B"))
            if max(current, total or 0, 1) >= scale
        )
        count = f"{current / scale:,.1f}" if scale > 1 else f"{current:,}"
        if total is not None:
            limit = f"{total / scale:,.1f}" if scale > 1 else f"{total:,}"
            count += f" / {limit}"
        return f"{count} {suffix}"
    return f"{current:,}" + (f" / {total:,}" if total is not None else "") + f" {unit}"


def _clock(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    return f"{minutes}:{seconds:02d}"


class Startup:
    def __init__(self, console, total):
        self.console = console
        self.total = total
        self.index = 0
        self.launched_at = monotonic()
        self.step_seconds = {}
        self._lock = RLock()

    @property
    def elapsed(self):
        return monotonic() - self.launched_at

    @contextmanager
    def step(self, name):
        self.index += 1
        self.name = name
        self.activity = ""
        self.result = None
        self.started = self.activity_started = monotonic()
        self.current = self.limit = None
        self.activity_origin = 0
        self.activity_finished = None
        self.unit = "tensors"
        self.last = self.started
        self.bucket = -1
        self._render()
        stop = Event()

        def heartbeat():
            interval = _TERMINAL_REFRESH if self.console.interactive else _LOG_REFRESH
            while not stop.wait(interval):
                with self._lock:
                    refresh = self.console.interactive or not self.limit
                    if (self.result is None and self.activity_finished is None
                            and refresh and monotonic() - self.last >= interval):
                        self._render()

        thread = Thread(target=heartbeat, name="shifter-startup-progress", daemon=True)
        thread.start()
        token = _observer.set(self)
        outcome = "Failed"
        try:
            yield self
            outcome = self.result or "Done"
        finally:
            _observer.reset(token)
            stop.set()
            thread.join()
            self._keep_progress()
            elapsed = monotonic() - self.started
            self.step_seconds[name] = elapsed
            self.console.finish_progress(
                f"{self._prefix()}  {outcome} ({elapsed:.1f} s)"
            )

    def _prefix(self):
        return f"{self.index}/{self.total}  {self.name}"

    def _keep_progress(self):
        if self.console.interactive and self.current is not None:
            self._render()
            self.console.finish_progress(keep=True)

    def _render(self):
        now = monotonic()
        self.last = now
        self.bucket = -1
        detail = self.activity or "In progress"
        head = f"{self._prefix()}  {detail}"
        width = self.console.progress_width
        elapsed = (self.activity_finished if self.activity_finished is not None else now) - self.activity_started
        timing = f"elapsed {_clock(elapsed)}"
        rate_label = ""
        if self.current is not None:
            advance = self.current - self.activity_origin
            if advance > 0 and elapsed >= _TERMINAL_REFRESH:
                rate = advance / elapsed
                if self.limit:
                    timing += f" | ETA {_clock(max(0, self.limit - self.current) / rate)}"
                rate_label = (f" | {_amount(int(rate), None, 'bytes')}/s" if self.unit == "bytes"
                              else f" | {rate:,.1f} {self.unit}/s")
            amount = _amount(self.current, self.limit, self.unit)
            if self.limit:
                percent = min(100, 100 * self.current // self.limit)
                self.bucket = percent // 25
                amount = f"{percent:3d}%  {amount}"
            if width is not None and len(amount) + len(timing) + len(rate_label) + 16 > width:
                rate_label = ""
            tail = f"{amount} | {timing}{rate_label}"
            if self.limit:
                available = 20 if width is None else width - len(head) - len(tail) - 5
                size = min(20, max(5, available))
                filled = size * percent // 100
                tail = f"[{'#' * filled}{'-' * (size - filled)}] {tail}"
        else:
            tail = timing
        if width is not None:
            head = head[:max(len(f"{self.index}/{self.total}"), width - len(tail) - 2)].rstrip()
        self.console.progress(f"{head}  {tail}")

    def update(self, activity, current=None, total=None, *, unit="tensors", name=None):
        with self._lock:
            changed = (activity != self.activity or unit != self.unit
                       or total != self.limit or (name is not None and name != self.name)
                       or (current is not None and self.current is not None and current < self.current))
            now = monotonic()
            if changed:
                self._keep_progress()
                self.activity_started = now
                self.activity_origin = current or 0
                self.activity_finished = None
            if name is not None:
                self.name = name
            self.activity, self.current, self.limit, self.unit = activity, current, total, unit
            percent = min(100, 100 * current // total) if current is not None and total else None
            if percent == 100 and self.activity_finished is None:
                self.activity_finished = now
            elapsed = now - self.last
            if self.console.interactive:
                due = elapsed >= _TERMINAL_REFRESH or percent == 100 and self.bucket < 4
            else:
                due = elapsed >= _LOG_REFRESH if percent is None else percent // 25 > self.bucket
            if changed or due:
                self._render()

    def complete(self, result):
        with self._lock:
            self.result = result


def startup_progress(label, current=None, total=None, *, unit="tensors", name=None):
    if observer := _observer.get():
        observer.update(label, current, total, unit=unit, name=name)


def startup_byte_progress(label):
    if observer := _observer.get():
        return lambda current, total: observer.update(label, current, total, unit="bytes")
    return None


def startup_detail(message):
    if observer := _observer.get():
        observer.console.line(message)
