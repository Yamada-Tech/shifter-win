"""Multi-sequence decode reaches one native batch after complete validation."""
from threading import RLock
from types import SimpleNamespace
import numpy as np
import pytest

from shifter.processing.cuda.scores import NativeScorePool
from shifter.recipes.contracts import ExecutionBatch
from shifter.recipes.types.cuda.execution import CudaExecution


class Program:
    def __init__(self):
        self.calls = []

    def execute_decode_batch(self, ids, positions, slots, output):
        self.calls.append(('batch', ids, positions, slots))
        return None, .25

    def execute(self, ids, positions, slot, selected, padded, output):
        self.calls.append(('single', ids, positions, slot))
        return None, .125


def execution():
    result = object.__new__(CudaExecution)
    result.closed = False
    result._lock = RLock()
    result.vocabulary = 16
    result.context_size = 128
    result.output_capacity = 8
    result.mtp = None
    result.program = Program()
    result._score_pool = NativeScorePool(0, 0, 16)
    result.resources = SimpleNamespace(_live={2, 5}, batch_size=128,
                                      frontiers=lambda: [0, 0, 6, 0, 0, 3])
    return result


def batch(positions=(3, 6), outputs=(1, 1)):
    return ExecutionBatch(np.array([7, 8], np.int32), np.array(positions, np.int32),
                          np.array([5, 2], np.int32), np.array(outputs, np.int8))


def test_one_forward_preserves_compact_row_order():
    e = execution()
    result = e.execute_batch(batch(), mode='default')
    assert e.program.calls == [('batch', [7, 8], [3, 6], [5, 2])]
    np.testing.assert_array_equal(result.rows, [0, 1])
    assert result.native_seconds == .25
    assert result.scores.shape == (2, 16)


def test_invalid_later_sequence_does_not_launch_or_mutate_earlier_sequence():
    e = execution()
    with pytest.raises(ValueError, match='frontier'):
        e.execute_batch(batch(positions=(3, 7)), mode='default')
    assert e.program.calls == []


def test_no_output_and_speculative_work_keep_their_existing_dispatch():
    e = execution()
    e.execute_batch(batch(outputs=(1, 0)), mode='default')
    assert [call[0] for call in e.program.calls] == ['single', 'single']
    e.program.calls.clear()
    e.mtp = object()
    e.execute_batch(batch(), mode='default')
    assert [call[0] for call in e.program.calls] == ['single', 'single']


@pytest.mark.parametrize('emit', [0, 1])
def test_single_row_uses_the_validated_sequence_and_requested_output(emit):
    e = execution()
    work = ExecutionBatch(np.array([7], np.int32), np.array([3], np.int32),
                          np.array([5], np.int32), np.array([emit], np.int8))
    result = e.execute_batch(work, mode='default')
    assert e.program.calls == [('single', [7], [3], 5)]
    np.testing.assert_array_equal(result.rows, [0] if emit else [])
    assert result.native_seconds == .125
    assert result.scores.shape == (emit, 16)


def test_single_row_rejects_a_stale_frontier_before_launch():
    e = execution()
    work = ExecutionBatch(np.array([7], np.int32), np.array([2], np.int32),
                          np.array([5], np.int32), np.array([1], np.int8))
    with pytest.raises(ValueError, match='frontier'):
        e.execute_batch(work, mode='default')
    assert e.program.calls == []


def test_optional_argmax_reuses_native_result_for_neutral_single_row():
    e = execution()

    def argmax(token, position, slot, output):
        e.program.calls.append(('argmax', token, position, slot))
        return 4, .125

    e.program.execute_with_argmax = argmax
    work = ExecutionBatch(np.array([7], np.int32), np.array([3], np.int32),
                          np.array([5], np.int32), np.array([1], np.int8),
                          request_argmax=True)
    result = e.execute_batch(work, mode='default')
    assert e.program.calls == [('argmax', 7, 3, 5)]
    assert result.greedy_tokens == (4,)
    assert result.scores.shape == (1, 16)


@pytest.mark.parametrize("supported,masked", [(True, False), (False, False), (True, True)])
def test_token_only_hint_preserves_scores_when_argmax_cannot_supply_them(supported, masked):
    e = execution()
    e.program.supports_token_only_greedy = supported
    targets = []

    def argmax(token, position, slot, output):
        targets.append(output)
        return 4, .125

    e.program.execute_with_argmax = argmax
    work = ExecutionBatch(np.array([7], np.int32), np.array([3], np.int32),
                          np.array([5], np.int32), np.array([1], np.int8),
                          token_mask=object() if masked else None,
                          request_argmax=True, return_scores=False)
    result = e.execute_batch(work, mode='default')
    if supported and not masked:
        assert targets == [0]
        assert result.greedy_tokens == (4,)
        assert result.scores is None
    else:
        assert result.scores.shape == (1, 16)
        if masked:
            assert targets == []
            assert result.greedy_tokens is None
        else:
            assert targets == [result.scores.data_ptr()]


@pytest.fixture(autouse=True)
def mock_score_storage(monkeypatch):
    import shifter

    def allocate(device, words):
        return SimpleNamespace(address=100)

    monkeypatch.setattr(shifter, "_cuda", SimpleNamespace(ScoreStorage=allocate),
                        raising=False)
