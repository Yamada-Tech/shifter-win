"""Periodic console view of cumulative scheduler work."""

from contextlib import contextmanager
from threading import Event, Thread


def status_line(before, after, *, peaks=None, interval=2):
    elapsed = after.at - before.at
    if elapsed <= 0:
        return None
    prefill = after.prefill - before.prefill
    prefill_seconds = after.prefill_seconds - before.prefill_seconds
    reused = after.reused - before.reused
    decode = after.decode - before.decode
    proposed = after.proposed - before.proposed
    accepted = after.accepted - before.accepted
    if not (prefill or reused or decode or proposed or after.running or after.waiting
            or after.submitted != before.submitted):
        return None
    prefill_rate = prefill / prefill_seconds if prefill_seconds > 0 else 0
    decode_rate = decode / elapsed
    prefill_display = "—" if not prefill_seconds and after.prefill_in_flight else f"{prefill_rate:,.0f}"
    line = (f"Prefill {prefill_display} tok/s | Decode {decode_rate:,.0f} tok/s"
            f" | Running {after.running} | Waiting {after.waiting}"
            f" | Slots {after.running}/{after.slots}")
    if reused:
        line += f" | Cached {reused:,} tok"
    if proposed:
        line += f" | MTP accepted {accepted / proposed:.0%}"
    if peaks is not None:
        if elapsed >= interval:
            if prefill_seconds >= .5:
                peaks["prefill"] = max(peaks.get("prefill", 0), prefill_rate)
            if decode:
                peaks["decode"] = max(peaks.get("decode", 0), decode_rate)
        for phase in ("prefill", "decode"):
            if phase in peaks:
                line += f" | Peak {phase} {peaks[phase]:,.0f} tok/s"
    return line


@contextmanager
def live_status(console, snapshot, interval=2):
    stop = Event()
    before = snapshot()
    peaks = {}

    def refresh():
        nonlocal before
        after = snapshot()
        line = status_line(before, after, peaks=peaks, interval=interval)
        before = after
        if line:
            console.line(line)

    def display():
        while not stop.wait(interval):
            refresh()

    thread = Thread(target=display, name="shifter-live-status", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()
        refresh()
