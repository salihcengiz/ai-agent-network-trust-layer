"""Scenario runners. Each returns plain data for the plots, the report and the dashboard."""

from __future__ import annotations

import numpy as np

from ..ledger import MICRO
from ..reputation import ReputationModel
from .config import SimConfig, farming_config, violations_config
from .engine import DEFENSES, compare, simulate
from .metrics import RunResult

IP_POOLS = (1, 5, 10, 25, 50, 100, 1000, 10000)
BUDGETS_USD = (0, 1, 2, 5, 10, 20, 50)
ABLATIONS = {
    "ATEL (full)": {},
    "No payment": {"use_payment": False},
    "No ML reputation": {"use_ml": False},
    "No reputation ordering": {"use_rep_scheduling": False},
}


def run_main(cfg: SimConfig, model: ReputationModel) -> dict[str, RunResult]:
    """Sybil flood with IP rotation and whitewashing, under each defense."""
    return compare(cfg, model)


def run_sweep_ip(cfg: SimConfig, model: ReputationModel, pools=IP_POOLS) -> list[dict]:
    """Honest goodput as the attacker rotates through more source addresses."""
    rows = []
    for pool in pools:
        c = cfg.updated(attack={"ip_pool": int(pool)})
        for kind in DEFENSES:
            s = simulate(c, kind, model).summary
            rows.append(
                {
                    "ip_pool": int(pool),
                    "defense": kind,
                    "goodput": s["goodput_honest"],
                    "attack_reach": s["attack_reach"],
                    "honest_blocked": s["honest_blocked"],
                }
            )
    return rows


def _exhausted_at(result: RunResult) -> int | None:
    """First tick at which the attacker had spent its whole budget.

    Each attacker wallet can strand less than one price unit, hence the tolerance.
    """
    a = result.cfg.attack
    if a.budget <= 0:
        return a.start
    spent = np.cumsum(result.series["charged"][2])
    hit = np.nonzero(spent > a.budget - a.n_humans * result.cfg.atel.price)[0]
    return int(hit[0]) if len(hit) else None


def run_sweep_budget(cfg: SimConfig, model: ReputationModel, budgets=BUDGETS_USD) -> list[dict]:
    """What a bigger attacker budget buys under ATEL."""
    rows = []
    for budget in budgets:
        c = cfg.updated(attack={"budget": int(budget * MICRO)})
        r = simulate(c, "atel", model)
        s = r.summary
        rows.append(
            {
                "budget_usd": float(budget),
                "goodput": s["goodput_honest"],
                "goodput_established": s["goodput_established"],
                "goodput_newcomer": s["goodput_newcomer"],
                "attack_served": s["attack_served"],
                "attack_reach": s["attack_reach"],
                "attacker_spend_usd": s["attacker_spend_usd"],
                "budget_exhausted_at": _exhausted_at(r),
            }
        )
    return rows


def run_ablation(cfg: SimConfig, model: ReputationModel) -> dict[str, RunResult]:
    """Main scenario with one ATEL mechanism switched off at a time."""
    return {name: simulate(cfg.updated(atel=changes), "atel", model, name=name) for name, changes in ABLATIONS.items()}


def run_farming(cfg: SimConfig, model: ReputationModel, strike: int | None = None) -> dict[str, RunResult]:
    """Sleeper Sybils farm reputation, then flood."""
    strike = strike if strike is not None else cfg.ticks // 2
    return compare(farming_config(cfg, strike), model)


def run_violations(cfg: SimConfig, model: ReputationModel, reference: RunResult | None = None) -> RunResult:
    """Attack traffic with forged, replayed, expired and out-of-policy credentials.

    ``reference`` is the same scenario without forged traffic (the main ATEL run).
    Comparing the two shows that impersonation leaves its victims' reputation untouched.
    """
    result = simulate(violations_config(cfg), "atel", model)
    if reference is None:
        reference = simulate(cfg, "atel", model)
    victims = result.extra.get("impersonated", [])
    demoted_here, demoted_ref = set(result.extra["demoted"]), set(reference.extra["demoted"])
    steady = [v for v in victims if v not in demoted_here and v not in demoted_ref]
    diffs = [abs(result.scores_end[v] - reference.scores_end[v]) for v in steady]
    result.summary["victims_demoted_only_with_forgeries"] = len((demoted_here - demoted_ref) & set(victims))
    result.summary["victim_score_max_abs_diff"] = max(diffs) if diffs else 0.0
    return result
