"""Serial recipe-contract runner used outside the serving scheduler."""

from __future__ import annotations

import numpy as np

from shifter.processing import GenerationSampler
from shifter.recipes.contracts import ExecutionBatch


def _batch(tokens, positions, sequence, output, *, request_argmax=False):
    count = len(tokens)
    outputs = np.zeros(count, dtype=np.int8)
    if output:
        outputs[-1] = 1
    return ExecutionBatch(
        np.asarray(tokens, dtype=np.int32),
        np.asarray(positions, dtype=np.int32),
        np.full(count, sequence, dtype=np.int32),
        outputs,
        request_argmax=request_argmax, return_scores=not request_argmax,
    )


def generate_tokens(execution, processor, tokens, policy, cancel=None):
    """Generate one request without placing request policy in a recipe.

    The serving path uses `ContinuousBatchScheduler`; this helper keeps focused
    recipe tests and embedded one-request callers on the same batch contract.
    """
    if not tokens:
        raise ValueError("generation requires at least one input token")
    resources = execution.resources
    if resources is None:
        raise RuntimeError("loaded execution has no sequence resources")
    sequence = resources.reserve(1)[0]
    history = list(tokens)
    sampler = GenerationSampler.for_execution(policy,execution)
    speculation = execution.speculation()
    session = None
    try:
        if speculation is not None:
            session = speculation.admit(sequence)
            yield from _generate_speculative(
                session, processor, history, policy, sampler, cancel
            )
            return
        result = None
        chunk = int(resources.batch_size)
        for start in range(0, len(tokens), chunk):
            part = tokens[start:start + chunk]
            result = execution.execute_batch(_batch(
                part,
                range(start, start + len(part)),
                sequence,
                start + len(part) == len(tokens),
            ))
        for index in range(policy.max_tokens):
            if cancel is not None and cancel.is_set():
                return
            greedy = getattr(result, "greedy_tokens", None)
            if greedy is not None and len(greedy) == 1 and sampler.can_reuse_argmax:
                token = int(greedy[0])
            elif result is not None and result.scores is not None and len(result.scores) == 1:
                token = sampler.sample(result.scores[0], history)
            else:
                raise RuntimeError("batch execution did not return one sampling row")
            yield token
            history.append(token)
            if token in policy.stop_token_ids or (
                not policy.ignore_eos and processor.is_eos(token)
            ):
                return
            result = execution.execute_batch(_batch(
                [token], [len(tokens) + index], sequence, True,
                request_argmax=sampler.can_reuse_argmax
            ))
    finally:
        try:
            if session is not None:
                session.close()
        finally:
            resources.release([sequence])


def _generate_speculative(session, processor, history, policy, sampler, cancel):
    """Drive proposal, verification and commit as runtime transactions."""
    scores = session.prefill(history)
    pending = sampler.sample(scores, history)
    sampler.prepare_speculation(session.depth, session.vocabulary)
    session.accept_initial(pending)
    history.append(pending)
    emitted = 1
    yield pending
    if (_stops(pending, processor, policy) or emitted >= policy.max_tokens):
        return
    while emitted < policy.max_tokens:
        if cancel is not None and cancel.is_set():
            return
        remaining = policy.max_tokens - emitted
        count = min(session.depth, max(0, remaining - 1))
        combined=getattr(session,'propose_verify',None)
        if combined is None:
            proposal = session.propose(pending, count, sampler)
            verification = session.verify(proposal)
        else:
            proposal,verification=combined(pending,count,sampler)
        committed, accepted = sampler.verify(
            verification.scores,
            history,
            list(proposal.tokens),
            proposal.draft_probabilities,
        )
        visible = []
        stopping = False
        for token in committed[:remaining]:
            visible.append(int(token))
            if _stops(token, processor, policy):
                stopping = True
                break
        if not visible:
            raise RuntimeError("speculative verification emitted no target token")
        continuing = not stopping and emitted + len(visible) < policy.max_tokens
        session.commit(
            verification,
            visible,
            min(accepted, len(visible)),
            continuing,
        )
        for token in visible:
            history.append(token)
            emitted += 1
            yield token
        if not continuing:
            return
        pending = visible[-1]


def _stops(token, processor, policy):
    return token in policy.stop_token_ids or (
        not policy.ignore_eos and processor.is_eos(token)
    )


__all__ = ["generate_tokens"]
