import numpy as np
import pytest

from shifter.processing import resolve_generation
from shifter.recipes.contracts import StepResult
from shifter.runtime.generation import generate_tokens


class Resources:
    batch_size = 2

    def __init__(self):
        self.live = False
        self.released = []

    def reserve(self, count):
        assert count == 1 and not self.live
        self.live = True
        return [3]

    def release(self, slots):
        self.live = False
        self.released.append(list(slots))


class Execution:
    def __init__(self):
        self.resources = Resources()
        self.batches = []

    def execute_batch(self, batch):
        self.batches.append(batch)
        rows = np.flatnonzero(batch.outputs).astype(np.int32)
        scores = []
        for row in rows:
            logits = np.zeros(32, np.float32)
            logits[int(batch.tokens[row]) + 1] = 10
            scores.append(logits)
        return StepResult(
            rows,
            np.asarray([np.argmax(row) for row in scores], np.int32),
            0.01,
            np.asarray(scores) if scores else None,
        )

    def speculation(self):
        return None


class Processor:
    def is_eos(self, token):
        return token == 7


def test_direct_generation_uses_chunked_batch_boundary_and_releases_state():
    execution = Execution()
    policy = resolve_generation(
        {"max_tokens": 3, "temperature": 0}, {}, set(), 20
    )

    tokens = list(generate_tokens(execution, Processor(), [1, 2, 3], policy))

    assert tokens == [4, 5, 6]
    assert [batch.tokens.tolist() for batch in execution.batches] == [
        [1, 2], [3], [4], [5], [6],
    ]
    assert [batch.positions.tolist() for batch in execution.batches] == [
        [0, 1], [2], [3], [4], [5],
    ]
    assert all(set(batch.sequences.tolist()) == {3} for batch in execution.batches)
    assert execution.resources.released == [[3]]


def test_direct_generation_stops_before_committing_eos_token():
    execution = Execution()
    policy = resolve_generation(
        {"max_tokens": 8, "temperature": 0}, {}, set(), 20
    )

    tokens = list(generate_tokens(execution, Processor(), [5, 6], policy))

    assert tokens == [7]
    assert len(execution.batches) == 1
    assert execution.resources.released == [[3]]


@pytest.mark.parametrize("combined", [False, True])
def test_runtime_owns_speculative_transactions_and_stopping(combined):
    from shifter.recipes.contracts import SpeculativeProposal, SpeculativeVerification

    class Session:
        depth = 3
        vocabulary = 16

        def __init__(self):
            self.calls = []

        def prefill(self, tokens):
            self.calls.append(("prefill", list(tokens)))
            scores = np.zeros(16, np.float32)
            scores[4] = 10
            return scores

        def accept_initial(self, token):
            self.calls.append(("initial", token))

        def propose(self, pending, count, sampler):
            self.calls.append(("propose", pending, count))
            return SpeculativeProposal((5, 6, 8)[:count])

        def verify(self, proposal):
            self.calls.append(("verify", proposal.tokens))
            rows = []
            for token in (*proposal.tokens, 9):
                scores = np.zeros(16, np.float32)
                scores[token] = 10
                rows.append(scores)
            return SpeculativeVerification(proposal, np.asarray(rows), "private")

        def commit(self, verification, tokens, accepted, continuing):
            self.calls.append(("commit", list(tokens), accepted, continuing))

        def close(self):
            self.calls.append(("close",))

    class Speculation:
        depth = 3

        def __init__(self):
            self.session = Session()

        def admit(self, target_slot):
            assert target_slot == 3
            return self.session

    execution = Execution()
    speculation = Speculation()
    if combined:
        def propose_verify(pending,count,sampler):
            speculation.session.calls.append(("combined",pending,count))
            proposal=speculation.session.propose(pending,count,sampler)
            return proposal,speculation.session.verify(proposal)
        speculation.session.propose_verify=propose_verify
    execution.speculation = lambda: speculation
    policy = resolve_generation(
        {"max_tokens": 8, "temperature": 0, "stop_token_ids": [6]}, {}, set(), 20
    )

    tokens = list(generate_tokens(execution, Processor(), [1, 2, 3], policy))

    assert tokens == [4, 5, 6]
    assert speculation.session.calls == [
        ("prefill", [1, 2, 3]),
        ("initial", 4),
        *([("combined",4,3)] if combined else []),
        ("propose", 4, 3),
        ("verify", (5, 6, 8)),
        ("commit", [5, 6], 2, False),
        ("close",),
    ]
    assert execution.resources.released == [[3]]
