"""Resolved generation sampling independent of request orchestration."""

from __future__ import annotations

import numpy as np


class GenerationSampler:
    """Apply a resolved generation policy to CPU scores."""

    def __init__(self, policy):
        self.policy = policy
        self._numpy_rng = None

    @classmethod
    def for_execution(cls, policy, execution):
        factory = getattr(execution, "create_sampler", None)
        if callable(factory):
            sampler = factory(policy)
            if sampler is not None:
                return sampler
        return cls(policy)

    def sample(self, scores, history):
        return self._sample_numpy(scores, history)

    uses_packed_history = False

    @property
    def greedy(self):
        return self.policy.temperature < 1e-5

    @property
    def can_reuse_argmax(self):
        """Whether an existing completed argmax already satisfies this policy."""
        p = self.policy
        return p.temperature == 0 and (p.repeat_last_n == 0 or (
            p.repeat_penalty == 1 and p.frequency_penalty == 0
            and p.presence_penalty == 0))

    def prepare_speculation(self, depth, vocabulary):
        pass

    def sample_draft(self, scores, slot):
        return int(np.argmax(np.asarray(scores))), None

    def draft_probabilities(self, count):
        return None

    def verify(self, scores, history, proposals, draft_probabilities=None):
        committed = []
        accepted = 0
        for index, proposal in enumerate([*proposals, None]):
            token = self._sample_numpy(
                np.asarray(scores[index]), [*history, *committed]
            )
            committed.append(token)
            if proposal is None or token != proposal:
                break
            accepted += 1
        return committed, accepted

    @staticmethod
    def verify_batch(samplers, verifications, histories, proposals):
        """Queue compatible independent CUDA requests; None selects scalar fallback."""
        backend = getattr(samplers[0], "batch_verify", None) if samplers else None
        if backend is not None:
            return backend(samplers, verifications, histories, proposals)
        return None

    def _sample_numpy(self, logits, history):
        policy = self.policy
        scores = np.asarray(logits, dtype=np.float32).copy()
        window = (
            history if policy.repeat_last_n == -1 else
            [] if policy.repeat_last_n == 0 else
            history[-policy.repeat_last_n:]
        )
        if window:
            ids, counts = np.unique(np.asarray(window, dtype=np.int64), return_counts=True)
            if policy.repeat_penalty != 1:
                values = scores[ids]
                scores[ids] = np.where(
                    values < 0,
                    values * policy.repeat_penalty,
                    values / policy.repeat_penalty,
                )
            scores[ids] -= policy.frequency_penalty * counts
            scores[ids] -= policy.presence_penalty
        if policy.temperature == 0:
            return int(np.argmax(scores))
        scores /= policy.temperature
        if policy.top_k and policy.top_k < scores.size:
            ids = np.argpartition(scores, -policy.top_k)[-policy.top_k:]
            candidate_scores = scores[ids]
        else:
            ids = np.arange(scores.size, dtype=np.int64)
            candidate_scores = scores
        probabilities = np.exp(candidate_scores - np.max(candidate_scores))
        probabilities /= probabilities.sum()
        if policy.min_p:
            probabilities[probabilities < probabilities.max() * policy.min_p] = 0
            probabilities /= probabilities.sum()
        if policy.top_p < 1:
            order = np.argsort(probabilities)[::-1]
            ordered = probabilities[order]
            cut = np.cumsum(ordered) - ordered >= policy.top_p
            probabilities[order[cut]] = 0
        probabilities /= probabilities.sum()
        if self._numpy_rng is None:
            self._numpy_rng = np.random.default_rng(policy.seed)
        return int(ids[int(self._numpy_rng.choice(probabilities.size, p=probabilities))])


__all__ = ["GenerationSampler"]
