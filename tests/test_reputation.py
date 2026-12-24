import math

import numpy as np
import pytest

from atel.reputation import FeatureTracker, ReputationModel, ReputationStore, Tier, window_features


def test_window_features():
    log_rate, diversity, failure = window_features(10, 5, 4, 20, served=8, failed=2)
    assert log_rate == pytest.approx(math.log1p(2.0))
    assert diversity == pytest.approx(0.2)
    assert failure == pytest.approx((2 + 0.2) / (8 + 2))


def test_tracker_waits_for_enough_evidence():
    tracker = FeatureTracker(n_targets=20)
    agent = b"a" * 32
    tracker.observe_attempt(agent, 1, tick=0)
    tracker.observe_attempt(agent, 2, tick=3)
    ids, X = tracker.collect(now=4, min_attempts=3)
    assert ids == [] and X.shape == (0, 3)
    tracker.observe_attempt(agent, 2, tick=7)  # evidence carries over to the next window
    tracker.observe_outcome(agent, failed=True)
    ids, X = tracker.collect(now=9, min_attempts=3)
    assert ids == [agent]
    assert X[0, 0] == pytest.approx(math.log1p(3 / 10))  # 3 attempts over ticks 0..9
    assert X[0, 1] == pytest.approx(2 / 20)
    ids, _ = tracker.collect(now=14, min_attempts=1)
    assert ids == []  # evidence was reset


def test_outcomes_for_unknown_agents_are_ignored():
    tracker = FeatureTracker(n_targets=20)
    tracker.observe_outcome(b"x" * 32, failed=True)
    assert tracker.collect(now=0, min_attempts=0)[0] == []


def test_ema_moves_toward_one_minus_p_and_reports_tier_changes():
    store = ReputationStore(init=0.5, alpha=0.3, free_threshold=0.75, reject_threshold=0.35)
    good, bad = b"g" * 32, b"b" * 32
    assert store.tier(good) is Tier.PAID  # new identities start without privileges
    changes = []
    for _ in range(3):
        changes += store.update([good, bad], np.array([0.0, 1.0]))
    assert store.score(good) == pytest.approx(1 - 0.5 * 0.7**3)
    assert store.score(bad) == pytest.approx(0.5 * 0.7**3)
    assert store.tier(good) is Tier.FREE and store.tier(bad) is Tier.REJECT
    assert (good, Tier.PAID, Tier.FREE) in changes and (bad, Tier.PAID, Tier.REJECT) in changes


def test_store_rejects_inconsistent_thresholds():
    with pytest.raises(ValueError):
        ReputationStore(init=0.8, free_threshold=0.75)


def test_model_roundtrip(tmp_path):
    model = ReputationModel(np.zeros(3), np.ones(3), np.array([1.0, 2.0, 3.0]), -1.0)
    path = tmp_path / "model.json"
    model.save(path)
    loaded = ReputationModel.load(path)
    X = np.array([[0.1, 0.2, 0.3], [1.0, 1.0, 1.0]])
    assert np.allclose(model.p_malicious(X), loaded.p_malicious(X))
    assert loaded.p_malicious(X)[1] > loaded.p_malicious(X)[0]
