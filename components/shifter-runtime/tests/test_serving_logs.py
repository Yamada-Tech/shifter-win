from dataclasses import replace
from io import StringIO
from threading import Event
from types import SimpleNamespace

import pytest

from shifter.runtime.scheduler import ServingSnapshot
from shifter.configuration import Profile
import shifter
from shifter.recipes.shifter.cuda import ShifterCudaRecipe
from shifter.installation import native_components
from shifter.weights import inspection
from shifter.server.console import Console
from shifter.server.launch import _report_serving_settings
from shifter.server.live import live_status, status_line
from shifter import startup as startup_module
from shifter.startup import Startup, startup_byte_progress, startup_progress


class Terminal(StringIO):
    def isatty(self):
        return True


@pytest.mark.parametrize("stream", [StringIO, Terminal])
def test_startup_progress_and_failure(stream, monkeypatch):
    monkeypatch.setenv("TERM", "xterm")
    output = stream()
    startup = Startup(Console(output), 4)
    with startup.step("Resolve model"):
        startup.update("Local artifact")
    with pytest.raises(ValueError):
        with startup.step("Prepare and load"):
            startup_progress("Preparing weights", name="Build prepared cache")
            startup_progress("Preparing tensors", 560, 787)
            startup_byte_progress("Writing canonical weights")(8000, None)
            raise ValueError("disk full")
    text = output.getvalue()
    assert "1/4  Resolve model  Done" in text
    assert "560 / 787 tensors" in text
    assert "8.0 KB" in text
    assert "2/4  Build prepared cache  Failed" in text
    if stream is Terminal:
        assert "\r" in text
        saved = [line.rsplit("\r", 1)[-1] for line in text.split("\n")]
        assert any("560 / 787 tensors" in line for line in saved)
        assert any("8.0 KB" in line for line in saved)
        assert text.count("\n") == 4
    else:
        assert "2/4  Build prepared cache  Preparing tensors" in text
        assert text.count("\n") > 2 and "\r" not in text
    assert "\x1b" not in text


def test_terminal_progress_shows_elapsed_rate_and_eta_for_a_resumed_download(monkeypatch):
    monkeypatch.setenv("TERM", "xterm")
    now = [10.0]
    monkeypatch.setattr(startup_module, "monotonic", lambda: now[0])
    output = Terminal()
    console = Console(output)
    with Startup(console, 1).step("Download GGUF"):
        report = startup_byte_progress("Downloading")
        report(2000, 8000)
        assert "ETA" not in output.getvalue()
        now[0] += 2
        report(4000, 8000)
        console.line("WARNING: retrying connection")
    text = output.getvalue()
    assert "4.0 / 8.0 KB | elapsed 0:02 | ETA 0:04 | 1.0 KB/s" in text
    assert "WARNING: retrying connection\n" in text
    assert text.count("\n") == 3
    assert text.endswith("1/1  Download GGUF  Done (2.0 s)\n")


def test_completed_progress_remains_visible_after_next_activity(monkeypatch):
    monkeypatch.setenv("TERM", "xterm")
    now = [10.0]
    monkeypatch.setattr(startup_module, "monotonic", lambda: now[0])
    output = Terminal()
    startup = Startup(Console(output), 2)
    with startup.step("Resolve model"):
        now[0] += 1
    with startup.step("Prepare and load"):
        startup_progress("Preparing tensors", 0, 100)
        now[0] += 2
        startup_progress("Preparing tensors", 100, 100)
        now[0] += 3
        startup_progress("Initializing GPU runtime")
    saved = [line.rsplit("\r", 1)[-1] for line in output.getvalue().split("\n")]
    assert any("100%" in line and "100 / 100 tensors" in line and "elapsed 0:02" in line
               for line in saved)
    assert saved[-2] == "2/2  Prepare and load  Done (5.0 s)"
    assert startup.step_seconds["Prepare and load"] == 5
    assert startup.elapsed == 6


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("stream", [StringIO, Terminal])
def test_preparation_shows_cache_tip_once_after_gpu_details(cached, stream, monkeypatch):
    monkeypatch.setenv("TERM", "xterm")
    output = stream()
    console = Console(output)

    def open_checkpoint(path):
        startup_progress("Preparing tensors", 50, 100)
        lines = [line.rsplit("\r", 1)[-1] for line in output.getvalue().split("\n")]
        assert output.getvalue().count("--prepared-cache") == (0 if cached else 1)
        if not cached and stream is Terminal:
            assert "GPU 0 NVIDIA RTX A6000" in lines[-3]
            assert "--prepared-cache" in lines[-2]
            assert "50 / 100 tensors" in lines[-1]
        startup_progress("Preparing tensors", 100, 100)
        startup_byte_progress("Loading model weights")(8000, 8000)
        raise ValueError("stop after checking preparation output")

    monkeypatch.setattr(native_components, "component_availability", lambda _: {"status": "compatible"})
    monkeypatch.setattr(shifter, "_cuda", SimpleNamespace(device_capabilities=lambda _: {
        "name": "NVIDIA RTX A6000", "architecture": "sm_86",
        "compiled_architecture": "80", "compatible": True,
    }), raising=False)
    monkeypatch.setattr(inspection, "reader_for", open_checkpoint)
    plan = SimpleNamespace(configuration={"device": 0, "artifact": "checkpoint.gguf"})
    with pytest.raises(ValueError, match="stop after checking preparation output"):
        with Startup(console, 1).step("Prepare and load"):
            ShifterCudaRecipe()._prepare(plan, None, persistent=cached)
    assert output.getvalue().count("--prepared-cache") == (0 if cached else 1)


def test_live_window_keeps_finished_work_and_excludes_idle_and_reused_tokens():
    idle = ServingSnapshot(at=10, submitted=0, prefill=0, reused=0, decode=0,
                           prefill_seconds=0, prefill_in_flight=False,
                           proposed=0, accepted=0, running=0, waiting=0, slots=4)
    done = replace(idle, at=12, submitted=1, prefill=4096, reused=1024,
                   prefill_seconds=1.6, decode=200, proposed=100, accepted=95)
    assert status_line(idle, done) == (
        "Prefill 2,560 tok/s | Decode 100 tok/s | Running 0 | Waiting 0 | Slots 0/4"
        " | Cached 1,024 tok | MTP accepted 95%"
    )
    two_batches = replace(done, prefill=8192, prefill_seconds=3.2)
    assert status_line(idle, two_batches) == status_line(idle, done)
    assert status_line(done, replace(done, at=14)) is None
    busy = replace(done, at=14, running=2, waiting=1)
    assert status_line(done, busy) == (
        "Prefill 0 tok/s | Decode 0 tok/s | Running 2 | Waiting 1 | Slots 2/4"
    )
    assert status_line(done, replace(busy, prefill_in_flight=True)) == (
        "Prefill — tok/s | Decode 0 tok/s | Running 2 | Waiting 1 | Slots 2/4"
    )


def test_live_peaks_skip_short_windows_and_brief_prefill():
    idle = ServingSnapshot(at=0, submitted=0, prefill=0, reused=0, decode=0,
                           prefill_seconds=0, prefill_in_flight=False,
                           proposed=0, accepted=0, running=0, waiting=0, slots=1)
    peaks = {}
    brief = replace(idle, at=2, prefill=512, prefill_seconds=.1)
    assert "Peak" not in status_line(idle, brief, peaks=peaks)
    sustained = replace(brief, at=4, prefill=4608, prefill_seconds=1.7, decode=200)
    assert "Peak prefill 2,560 tok/s | Peak decode 100 tok/s" in status_line(brief, sustained, peaks=peaks)
    partial = replace(sustained, at=4.25, decode=250)
    assert "Decode 200 tok/s" in status_line(sustained, partial, peaks=peaks)
    assert peaks["decode"] == 100


def test_startup_reports_effective_settings_and_warns_on_deviations(caplog):
    output = StringIO()
    profile = Profile(model="checkpoint.gguf", scheduling={"max_batch_tokens": 4096})
    plan = SimpleNamespace(configuration={"kv_dtype": "int8", "mtp_depth": 3, "context_size": 8192,
                                          "cuda_graphs": True, "gguf_mtp_proposal_format": "SQ4-G8A1S1",
                                          "mtp_proposal_format": "SQ4-G8A1S1"})
    execution = SimpleNamespace(
        capabilities=lambda: {"kv_cache_dtype": "bf16", "cuda_graphs": False, "sampling_backend": "native"},
        speculation=lambda: SimpleNamespace(depth=2),
    )
    scheduler = SimpleNamespace(serving_settings=lambda _: dict(
        slots=1, batch_tokens=2048, prefill_chunk=None, mixed_prefill_chunk=512, chunked_prefill=True,
    ))
    deployment = SimpleNamespace(id="public-model", physical_model="checkpoint", execution=execution,
                                 context_size=8192, defaults={"temperature": .6, "stop": ["private"]}, locks=())
    _report_serving_settings(Console(output), profile, plan, deployment, scheduler)
    assert "KV BF16 | MTP2 (SQ4-G8A1S1; GGUF) | CUDA graphs off" in output.getvalue()
    assert "Prefill chunks auto (2,048 alone, 512 with decode ready)" in output.getvalue()
    assert "temperature=0.6" in output.getvalue()
    assert "private" not in output.getvalue()
    assert {record.args[1] for record in caplog.records} == {
        "batch token budget", "KV cache dtype", "MTP depth", "CUDA graphs",
    }


@pytest.mark.parametrize("stream", [StringIO, Terminal])
def test_live_status_appends_lines_and_keeps_them_when_idle(stream):
    idle = ServingSnapshot(at=10, submitted=0, prefill=0, reused=0, decode=0,
                           prefill_seconds=0, prefill_in_flight=False,
                           proposed=0, accepted=0, running=0, waiting=0, slots=4)
    busy = replace(idle, at=12, submitted=1, prefill=4000, prefill_seconds=1, running=1)
    done = replace(busy, at=14, decode=100, running=0)
    quiet = replace(done, at=16)
    snapshots = iter((idle, busy, done, quiet))
    observed_idle = Event()

    def snapshot():
        sample = next(snapshots, quiet)
        if sample is quiet:
            observed_idle.set()
        return sample

    output = stream()
    with live_status(Console(output), snapshot, interval=.01):
        assert observed_idle.wait(2)
    assert output.getvalue() == (
        "Prefill 4,000 tok/s | Decode 0 tok/s | Running 1 | Waiting 0 | Slots 1/4 | Peak prefill 4,000 tok/s\n"
        "Prefill 0 tok/s | Decode 50 tok/s | Running 0 | Waiting 0 | Slots 0/4"
        " | Peak prefill 4,000 tok/s | Peak decode 50 tok/s\n"
    )
