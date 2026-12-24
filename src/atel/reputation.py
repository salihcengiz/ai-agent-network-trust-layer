"""Behavioural reputation: features, a tiny ML model, and score tiers.

The gateway observes only authenticated traffic. For each agent it accumulates:

* request rate          ``log1p(attempts per tick)``
* target diversity      ``distinct targets / number of targets``
* failure rate          ``failed / served``, smoothed toward a prior

At the end of every reputation window, agents with enough evidence (at least
``min_attempts`` attempts since their last update) are scored by a logistic
regression model, which gives ``p_malicious``. Their reputation moves toward
``1 - p_malicious`` with an exponential moving average. Agents with too little
evidence keep accumulating until they have enough, so low-rate honest agents are
still scored, just less often.

Tiers: FREE (score >= free_threshold), PAID (in between), REJECT (score < reject_threshold).
A new identity starts at ``init`` (0.5 by default), which is in the PAID tier:
identities are free, but a new identity has no privileges.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path

import numpy as np

FEATURES = ("log_rate", "target_diversity", "failure_rate")


class Tier(IntEnum):
    REJECT = 0
    PAID = 1
    FREE = 2


def window_features(
    attempts: int,
    ticks: int,
    distinct_targets: int,
    n_targets: int,
    served: int,
    failed: int,
    fail_prior: float = 0.1,
    prior_weight: float = 2.0,
) -> tuple[float, float, float]:
    rate = attempts / max(1, ticks)
    failure = (failed + fail_prior * prior_weight) / (served + prior_weight)
    return (math.log1p(rate), distinct_targets / n_targets, failure)


@dataclass(slots=True)
class _Evidence:
    since: int
    attempts: int = 0
    served: int = 0
    failed: int = 0
    targets: set[int] = field(default_factory=set)


class FeatureTracker:
    """Accumulates behavioural evidence per agent, from authenticated traffic only."""

    def __init__(self, n_targets: int, *, fail_prior: float = 0.1, prior_weight: float = 2.0) -> None:
        self.n_targets = n_targets
        self.fail_prior = fail_prior
        self.prior_weight = prior_weight
        self._evidence: dict[bytes, _Evidence] = {}

    def observe_attempt(self, agent: bytes, target: int, tick: int) -> None:
        evidence = self._evidence.get(agent)
        if evidence is None:
            evidence = self._evidence[agent] = _Evidence(since=tick)
        evidence.attempts += 1
        evidence.targets.add(target)

    def observe_outcome(self, agent: bytes, failed: bool) -> None:
        evidence = self._evidence.get(agent)
        if evidence is not None:
            evidence.served += 1
            evidence.failed += int(failed)

    def collect(self, now: int, min_attempts: int = 3) -> tuple[list[bytes], np.ndarray]:
        """Features for agents with enough evidence. Their evidence is reset afterwards."""
        ids: list[bytes] = []
        rows: list[tuple[float, float, float]] = []
        for agent, ev in list(self._evidence.items()):
            if ev.attempts < min_attempts:
                continue
            rows.append(
                window_features(
                    ev.attempts,
                    now + 1 - ev.since,
                    len(ev.targets),
                    self.n_targets,
                    ev.served,
                    ev.failed,
                    self.fail_prior,
                    self.prior_weight,
                )
            )
            ids.append(agent)
            del self._evidence[agent]
        return ids, np.asarray(rows, dtype=float).reshape(-1, len(FEATURES))


@dataclass
class ReputationModel:
    """Standardised logistic regression; weights come from ``atel.sim.train``."""

    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float

    def p_malicious(self, X: np.ndarray) -> np.ndarray:
        z = ((np.asarray(X, dtype=float) - self.mean) / self.scale) @ self.coef + self.intercept
        return 1.0 / (1.0 + np.exp(-z))

    def to_dict(self) -> dict:
        return {
            "features": list(FEATURES),
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "coef": self.coef.tolist(),
            "intercept": float(self.intercept),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ReputationModel":
        if tuple(data.get("features", FEATURES)) != FEATURES:
            raise ValueError("model was trained on different features")
        return cls(
            mean=np.asarray(data["mean"], dtype=float),
            scale=np.asarray(data["scale"], dtype=float),
            coef=np.asarray(data["coef"], dtype=float),
            intercept=float(data["intercept"]),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "ReputationModel":
        return cls.from_dict(json.loads(Path(path).read_text()))


class ReputationStore:
    """Per-agent scores in [0, 1], updated by EMA, mapped to admission tiers."""

    def __init__(
        self,
        *,
        init: float = 0.5,
        alpha: float = 0.3,
        free_threshold: float = 0.75,
        reject_threshold: float = 0.35,
    ) -> None:
        if not 0.0 <= reject_threshold <= init < free_threshold <= 1.0:
            raise ValueError("need reject_threshold <= init < free_threshold")
        self.init = init
        self.alpha = alpha
        self.free_threshold = free_threshold
        self.reject_threshold = reject_threshold
        self._scores: dict[bytes, float] = {}

    def score(self, agent: bytes) -> float:
        return self._scores.get(agent, self.init)

    def tier_of(self, score: float) -> Tier:
        if score >= self.free_threshold:
            return Tier.FREE
        if score < self.reject_threshold:
            return Tier.REJECT
        return Tier.PAID

    def tier(self, agent: bytes) -> Tier:
        return self.tier_of(self.score(agent))

    def set(self, agent: bytes, score: float) -> None:
        """Set a score directly, e.g. to seed a scenario or in tests."""
        self._scores[agent] = score

    def update(self, ids: list[bytes], p_malicious: np.ndarray) -> list[tuple[bytes, Tier, Tier]]:
        """Apply one EMA step per agent. Returns ``(agent, old_tier, new_tier)`` for tier changes."""
        changes = []
        a = self.alpha
        for agent, p in zip(ids, p_malicious):
            old = self.score(agent)
            new = (1.0 - a) * old + a * (1.0 - float(p))
            self._scores[agent] = new
            old_tier, new_tier = self.tier_of(old), self.tier_of(new)
            if old_tier != new_tier:
                changes.append((agent, old_tier, new_tier))
        return changes

    def __len__(self) -> int:
        return len(self._scores)
