import numpy as np

from shifter.processing import ModelProcessor
from shifter.recipes.contracts import StepResult
from shifter.recipes.prepared import SharedPreparedRecipe
from shifter.runtime import InferenceService, ModelDeployment


class Backend:
    context_size = 32

    def __init__(self):
        self.closed = False
        self.resources = Resources()

    def tokenize(self, text):
        return [int(value) for value in text.split()]

    def tokenize_chat(self, text):
        return [99, *self.tokenize(text)]

    def detokenize(self, tokens):
        return " ".join(map(str, tokens))

    def format_chat(self, messages, options):
        del options
        return " ".join(message["content"] for message in messages)

    def is_eos(self, token):
        return token == 0

    def capabilities(self, mode):
        del mode
        return {"sampling": True}

    def memory_statistics(self):
        return {}

    def execute_batch(self, batch, *, mode):
        del mode
        rows = np.flatnonzero(batch.outputs).astype(np.int32)
        scores = []
        for row in rows:
            logits = np.zeros(16, dtype=np.float32)
            logits[(int(batch.tokens[row]) + 1) % len(logits)] = 10
            scores.append(logits)
        self.resources.frontier += len(batch.tokens)
        return StepResult(
            rows, np.asarray([np.argmax(row) for row in scores], np.int32),
            0.01, np.asarray(scores) if scores else None,
        )

    def close(self):
        self.closed = True


class Resources:
    batch_size = 8

    def __init__(self):
        self.live = False
        self.frontier = 0

    def reserve(self, count):
        assert count == 1 and not self.live
        self.live = True
        self.frontier = 0
        return [0]

    def release(self, slots):
        assert slots == [0]
        self.live = False


def test_prepared_processor_owns_text_interface_outside_loaded_execution():
    backend = Backend()
    prepared = SharedPreparedRecipe(backend, {"default": None})
    loaded = prepared.bind("default")

    assert isinstance(prepared.processor, ModelProcessor)
    assert prepared.processor.encode("1 2") == [1, 2]
    assert prepared.processor.encode(
        "", messages=[{"role": "user", "content": "3 4"}]
    ) == [99, 3, 4]
    assert prepared.processor.decode([1, 2]) == "1 2"
    assert not hasattr(loaded, "tokenize")
    assert not hasattr(loaded, "detokenize")


def test_service_uses_deployment_processor_and_shared_owner_lifecycle():
    backend = Backend()
    prepared = SharedPreparedRecipe(backend, {"default": None})
    loaded = prepared.bind("default")
    deployment = ModelDeployment(
        "demo", "demo", "default", loaded, 32,
        processor=prepared.processor,
    )
    service = InferenceService([deployment], owners=[prepared])

    completion = service.complete(
        "demo", "1 2", {"max_tokens": 2, "temperature": 0}
    )

    assert completion.tokens == [3, 4]
    assert completion.text == "3 4"
    service.close()
    assert backend.closed


def test_nonstreaming_completion_defers_decode_and_preserves_token_stops(monkeypatch):
    backend = Backend()
    prepared = SharedPreparedRecipe(backend, {"default": None})
    deployment = ModelDeployment("demo", "demo", "default", prepared.bind("default"),
                                 32, processor=prepared.processor)
    service = InferenceService([deployment], owners=[prepared])
    decoded = []
    original = service._decode
    def decode(row, tokens):
        decoded.append(tuple(tokens))
        return original(row, tokens)
    monkeypatch.setattr(service, '_decode', decode)
    try:
        result = service.complete('demo', '1', {'temperature': 0., 'max_tokens': 5})
        assert result.tokens == [2, 3, 4, 5, 6] and result.text == '2 3 4 5 6'
        assert decoded == [(2, 3, 4, 5, 6)]
        decoded.clear()
        result = service.complete('demo', '1', {'temperature': 0., 'max_tokens': 5,
                                               'stop_token_ids': [4]})
        assert result.tokens == [2, 3, 4] and result.text == '2 3'
        assert result.finish_reason == 'stop'
        assert decoded == [(2, 3, 4), (2, 3)]
        decoded.clear()
        result = service.complete('demo', '14', {'temperature': 0., 'max_tokens': 5})
        assert result.tokens == [15, 0] and result.text == '15'
        assert result.finish_reason == 'stop'
        assert decoded == [(15, 0), (15,)]
    finally:
        service.close()
