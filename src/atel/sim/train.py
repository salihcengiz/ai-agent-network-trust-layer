"""Train the reputation model: logistic regression on three behavioural features.

Training data comes from a calibration run without any defense, with a different
seed from the evaluation runs. The run mixes honest casual and power agents with
flooding and low-and-slow attackers whose parameters are jittered. Feature windows
are extracted by the same ``FeatureTracker`` the gateway uses, and the labels are
ground truth. The model is fit on a stratified 70% split and evaluated on the
remaining 30%.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from ..reputation import FEATURES, FeatureTracker, ReputationModel
from .agents import Request
from .config import SimConfig, calibration_config
from .defenses import NoDefense
from .engine import simulate


class _Observer(NoDefense):
    """No defense, but logs the gateway's behavioural features with ground-truth labels."""

    name = "calibration"

    def __init__(self, n_targets: int, window: int, min_attempts: int) -> None:
        self.tracker = FeatureTracker(n_targets)
        self.window = window
        self.min_attempts = min_attempts
        self.label: dict[bytes, int] = {}
        self.profile: dict[bytes, str] = {}
        self.rows: list[np.ndarray] = []
        self.ids: list[bytes] = []

    def admit(self, reqs: list[Request], t: int) -> list[Request]:
        for r in reqs:
            agent = r.sender
            self.label[agent.pk] = int(agent.malicious)
            self.profile[agent.pk] = agent.profile
            self.tracker.observe_attempt(agent.pk, r.target, t)
        return list(reqs)

    def on_served(self, req: Request, t: int) -> None:
        self.tracker.observe_outcome(req.sender.pk, not req.valid)

    def end_tick(self, t: int) -> list:
        if (t + 1) % self.window == 0:
            ids, X = self.tracker.collect(t, self.min_attempts)
            if ids:
                self.rows.append(X)
                self.ids.extend(ids)
        return []


def collect_training_data(cfg: SimConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Feature windows ``X``, labels ``y`` (1 = malicious) and agent profiles."""
    data_cfg = calibration_config(cfg).updated(seed=cfg.seed + 1000, crypto="fast")
    observer = _Observer(data_cfg.n_targets, data_cfg.atel.window, data_cfg.atel.min_attempts)
    simulate(data_cfg, observer)
    X = np.vstack(observer.rows)
    y = np.array([observer.label[pk] for pk in observer.ids])
    profiles = np.array([observer.profile[pk] for pk in observer.ids])
    return X, y, profiles


def train_model(cfg: SimConfig) -> tuple[ReputationModel, dict]:
    X, y, profiles = collect_training_data(cfg)
    X_tr, X_te, y_tr, y_te, _, prof_te = train_test_split(
        X, y, profiles, test_size=0.3, stratify=y, random_state=cfg.seed
    )
    scaler = StandardScaler().fit(X_tr)
    clf = LogisticRegression(class_weight="balanced", max_iter=1000).fit(scaler.transform(X_tr), y_tr)
    model = ReputationModel(scaler.mean_.copy(), scaler.scale_.copy(), clf.coef_[0].copy(), float(clf.intercept_[0]))

    p = model.p_malicious(X_te)
    pred = (p >= 0.5).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(y_te, pred, average="binary", zero_division=0)
    fpr, tpr, _ = roc_curve(y_te, p)
    keep = np.unique(np.linspace(0, len(fpr) - 1, min(len(fpr), 200)).astype(int))
    per_profile = {
        prof: float(pred[prof_te == prof].mean()) for prof in sorted(set(prof_te.tolist()))
    }  # share flagged malicious: recall for attacker profiles, false-positive rate for honest ones
    metrics = {
        "n_windows": int(len(y)),
        "n_train": int(len(y_tr)),
        "n_test": int(len(y_te)),
        "malicious_share": float(y.mean()),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc_score(y_te, p)),
        "confusion_matrix": confusion_matrix(y_te, pred).tolist(),  # [[TN, FP], [FN, TP]]
        "flagged_share_by_profile": per_profile,
        "coefficients": dict(zip(FEATURES, (float(c) for c in model.coef))),
        "intercept": model.intercept,
        "roc": {"fpr": fpr[keep].tolist(), "tpr": tpr[keep].tolist()},
    }
    return model, metrics


def train_and_save(cfg: SimConfig, out_dir: Path) -> tuple[ReputationModel, dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    model, metrics = train_model(cfg)
    model.save(out_dir / "model.json")
    (out_dir / "ml_metrics.json").write_text(json.dumps(metrics, indent=2))
    return model, metrics


def load_or_train(cfg: SimConfig, out_dir: Path) -> ReputationModel:
    path = out_dir / "model.json"
    if path.exists():
        return ReputationModel.load(path)
    return train_and_save(cfg, out_dir)[0]
