"""End-to-end checks on a small scenario: the qualitative results the report relies on."""

import math

import pytest

from atel.sim import experiments as ex
from atel.sim.config import SimConfig, quick
from atel.sim.engine import compare, simulate
from atel.sim.train import train_model


@pytest.fixture(scope="module")
def cfg():
    return quick(SimConfig(seed=3))


@pytest.fixture(scope="module")
def model(cfg):
    model, metrics = train_model(cfg)
    assert metrics["roc_auc"] > 0.95
    return model


@pytest.fixture(scope="module")
def main(cfg, model):
    return compare(cfg, model)


def test_attack_hurts_baselines_but_not_atel(main):
    none, iprl, atel = (main[k].summary for k in ("none", "iprl", "atel"))
    assert none["goodput_before_attack"] > 0.99
    assert none["goodput_honest"] < 0.5
    assert iprl["goodput_honest"] < 0.5  # rotating IPs defeat the limiter
    assert atel["goodput_honest"] > 0.95
    assert atel["goodput_established"] > 0.97


def test_atel_makes_the_attacker_pay_and_bans_sybils(main, cfg):
    s = main["atel"].summary
    assert main["none"].summary["attacker_spend_usd"] == 0
    assert s["attacker_spend_usd"] > 0
    assert s["attacker_spend_usd"] <= cfg.attack.budget / 1e6
    assert s["attack_reach"] < main["none"].summary["attack_reach"]
    assert s["identities_banned_pct"] > 90
    assert s["honest_ever_banned_pct"] == 0
    assert s["ledger_valid"]


def test_runs_are_deterministic(cfg, model, main):
    again = simulate(cfg, "atel", model).summary
    assert again == main["atel"].summary


def test_fast_and_real_crypto_give_identical_results(model):
    tiny = quick(quick(SimConfig(seed=5)))
    fast = simulate(tiny, "atel", model).summary
    real = simulate(tiny.updated(crypto="ed25519"), "atel", model).summary
    assert fast == real


def test_ip_rate_limit_only_works_against_few_addresses(cfg, model):
    few = simulate(cfg.updated(attack={"ip_pool": 1}), "iprl", model).summary
    many = simulate(cfg.updated(attack={"ip_pool": 5000}), "iprl", model).summary
    assert few["goodput_honest"] > 0.9
    assert many["goodput_honest"] < 0.5


def test_violations_are_all_blocked_without_hurting_victims(cfg, model, main):
    r = ex.run_violations(cfg, model, main["atel"])
    s = r.summary
    assert s["violations_sent"] > 0
    assert s["violations_blocked_pct"] == 100
    assert s["victims_demoted_only_with_forgeries"] == 0
    assert s["victim_score_max_abs_diff"] < 1e-12
    assert set(r.reasons["violations"]) == {
        "impersonation", "replay", "forged_chain", "expired", "scope_escalation", "unregistered_root"
    }


def test_farming_damage_is_short(cfg, model):
    r = ex.run_farming(cfg, model)["atel"]
    s = r.summary
    assert s["sleepers_free_at_strike_pct"] > 90
    assert s["sleeper_demotion_delay"] <= cfg.atel.window
    assert s["ticks_below_90pct"] <= 2 * cfg.atel.window
    assert s["farming_cost_usd"] > 0


def test_ablation_shows_each_mechanism(cfg, model):
    results = ex.run_ablation(cfg, model)
    full = results["ATEL (full)"].summary
    assert results["No payment"].summary["attacker_spend_usd"] == 0
    assert results["No payment"].summary["attack_reach"] > full["attack_reach"]
    assert results["No ML reputation"].summary["goodput_honest"] < full["goodput_honest"] - 0.05
    assert results["No reputation ordering"].summary["goodput_honest"] < full["goodput_honest"] - 0.05
    assert math.isnan(results["No ML reputation"].summary["time_to_ban_mean"])
