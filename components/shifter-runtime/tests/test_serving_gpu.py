"""Opt-in public CLI and HTTP smoke for a native Qwen CUDA checkpoint."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
import signal
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import pytest


def wait_until(check, seconds=15):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if result := check():
            return result
        time.sleep(.05)
    raise AssertionError("condition did not become true")


@pytest.fixture
def serving_cache(tmp_path):
    if cache := os.environ.get("SHIFTER_TEST_SERVING_CACHE"):
        Path(cache).mkdir(parents=True, exist_ok=True)
        yield cache
    else:
        with tempfile.TemporaryDirectory(prefix="cache-", dir=tmp_path) as cache:
            yield cache


@pytest.mark.parametrize(("model_variable", "architecture"), [
    pytest.param("SHIFTER_TEST_SERVING_MODEL", "qwen3_5", id="dense"),
    pytest.param("SHIFTER_TEST_SERVING_MOE_MODEL", "qwen3_5_moe", id="moe"),
])
def test_two_slot_native_serving(tmp_path, serving_cache, model_variable, architecture):
    if not (model_path := os.environ.get(model_variable)):
        message = f"set {model_variable} to a native {architecture} MTP GGUF"
        if os.environ.get("SHIFTER_REQUIRE_SERVING_MODELS") == "1":
            pytest.fail(message)
        pytest.skip(message)
    import openai
    import httpx
    from shifter.weights import inspect_artifact

    model = Path(model_path).resolve(strict=True)
    assert inspect_artifact(model).architecture == architecture
    logfile = tmp_path / "server.log"
    with logfile.open("w") as log:
        process = subprocess.Popen([
            sys.executable, "-u", "-m", "shifter.cli", "serve",
            "--model", str(model), "--parallel", "2",
            "--port", "0", "--api-key", "smoke",
            "--context-size", "1024", "--speculative", "mtp", "--speculative-tokens", "3",
            "--mtp-draft-head", "full", "--kv-cache-dtype", "int8",
            "--kv-cache-rotation", "qkv", "--chat-template-kwargs", '{"enable_thinking":false}',
            "--max-output-tokens", "64", "--prefill-chunk-size", "256",
        ], stdout=log, stderr=subprocess.STDOUT,
           env={**os.environ, "TMPDIR": str(Path(serving_cache).resolve())})
    try:
        def ready():
            text = logfile.read_text()
            for line in text.splitlines():
                if line.startswith('{"status": "ready"'):
                    return json.loads(line)
            if process.poll() is not None:
                pytest.fail(text[-5000:])

        info = wait_until(ready, seconds=240)
        base = f"http://127.0.0.1:{info['port']}"
        with openai.OpenAI(base_url=base + "/v1", api_key="smoke", timeout=30,
                           max_retries=0) as client, httpx.Client(base_url=base, timeout=5) as inspect:
            _check_serving(client, inspect, openai, process)
    finally:
        if process.poll() is None:
            process.terminate()
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    assert process.returncode == 0, logfile.read_text()[-5000:]


def _check_serving(client, inspect, openai, process):
    assert inspect.get("/health").json() == {"status": "ok"}
    assert inspect.get("/v1/models").status_code == 401
    model = client.models.list().data[0].id
    headers = {"Authorization": "Bearer smoke"}

    def stats():
        data = inspect.get("/v1/stats", headers=headers).json()
        runtime = next(row for row in data["resources"] if row["kind"] == "runtime")
        pool = runtime["resources"]["memory"][0]["state_pool"]
        return data["server"], runtime, pool

    def chat(prompt, **kwargs):
        return client.chat.completions.create(model=model, temperature=0,
            messages=[{"role": "user", "content": prompt}], **kwargs)

    def next_content(iterator):
        for item in iterator:
            if item.choices and item.choices[0].delta.content:
                return item.choices[0].delta.content
        pytest.fail("stream ended before any text was emitted")

    def collect(iterator):
        parts, finish, usage = [], None, None
        for item in iterator:
            if item.choices:
                choice = item.choices[0]
                parts.append(choice.delta.content or "")
                finish = choice.finish_reason or finish
            else:
                usage = item.usage or usage
        assert finish in ("stop", "length")
        return "".join(parts), finish, usage

    with pytest.raises(openai.BadRequestError) as error:
        chat("Hello", max_tokens=1024, stream=True)
    assert error.value.body["code"] == "context_overflow"

    raw = client.completions.create(model=model, prompt="One plus one equals", temperature=0,
                                    max_tokens=8)
    assert raw.choices[0].text.strip()
    assert raw.usage.total_tokens == raw.usage.prompt_tokens + raw.usage.completion_tokens

    prompt = "Say why leaves are green in two short sentences."
    ordinary = chat(prompt, extra_body={"include_performance": True})
    assert 0 < ordinary.usage.completion_tokens <= 64
    assert ordinary.model_extra["shifter"]["performance"]["speculative"]["verification_rounds"] > 0

    prompts = (
        "List the integers 1 to 500, in order, separated by commas. Do not omit any.",
        "Write a story of at least 500 words about a lighthouse keeper fixing a radio in a storm.",
    )
    with ThreadPoolExecutor(max_workers=2) as workers:
        jobs = [workers.submit(chat, text, stream=True, max_tokens=440, extra_body={"ignore_eos": True})
                for text in prompts]
        with jobs[0].result() as first, jobs[1].result() as second:
            first_events, second_events = iter(first), iter(second)
            assert next_content(first_events)
            surviving_prefix = next_content(second_events)
            wait_until(lambda: stats()[2]["leased"] == 2)
            survivor = workers.submit(collect, second_events)
            first.close()
            with chat(prompt, stream=True, stream_options={"include_usage": True}) as replacement:
                text, finish, usage = collect(replacement)
            assert text == ordinary.choices[0].message.content
            assert finish == ordinary.choices[0].finish_reason
            assert usage == ordinary.usage
            assert not survivor.done(), "replacement had to wait for the surviving stream"
            assert len(surviving_prefix + survivor.result()[0]) > 50

    def idle():
        server, runtime, pool = stats()
        return (server, pool) if runtime["running"] == runtime["waiting"] == pool["leased"] == 0 else None

    server, pool = wait_until(idle)
    assert pool == {"capacity": 2, "leased": 0}
    assert server["cancelled_requests_total"] == 1
    assert server["failed_requests_total"] == 0


    # Keep one decode active while a second request crosses multiple prefill chunks.
    long_prompt = "Read this list and state its repeated word: " + "data " * 620
    with ThreadPoolExecutor(max_workers=1) as workers:
        with chat(prompts[0], stream=True, max_tokens=200,
                  extra_body={"ignore_eos": True}) as decode:
            events = iter(decode)
            assert next_content(events)
            prefill = workers.submit(chat, long_prompt, max_tokens=32)
            wait_until(lambda: stats()[2]["leased"] == 2)
            assert next_content(events)
            assert collect(events)[1] == "length"
            answer = prefill.result()
            assert answer.usage.prompt_tokens > 256
            assert answer.usage.completion_tokens > 0

    with chat(prompts[0], stream=True, max_tokens=200,
              extra_body={"ignore_eos": True}) as draining:
        events = iter(draining)
        assert next_content(events)
        process.send_signal(signal.SIGTERM)
        def draining_health():
            response = inspect.get("/health")
            return response if response.status_code == 503 else None

        response = wait_until(draining_health)
        assert response.json() == {"status": "draining"}
        with pytest.raises(openai.APIStatusError) as error:
            chat(prompt)
        assert error.value.status_code == 503
        assert error.value.body["code"] == "server_draining"
        assert collect(events)[1] == "length"
    process.wait(timeout=15)
