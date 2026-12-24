"""Results on disk: ``summary.json`` (machine-readable) and ``summary.md`` (tables).

Each CLI command updates its own section of ``summary.json``; ``summary.md`` is
re-rendered from whatever sections exist.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from .metrics import RunResult

SYSTEMS = ("none", "iprl", "atel")
SYSTEM_LABEL = {"none": "No defense", "iprl": "IP rate limit", "atel": "ATEL"}


def _clean(value):
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


def load(out_dir: Path) -> dict:
    path = out_dir / "summary.json"
    return json.loads(path.read_text()) if path.exists() else {}


def update(out_dir: Path, section: str, data) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = load(out_dir)
    summary[section] = _clean(data)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "summary.md").write_text(render(summary))
    return summary


def run_section(results: dict[str, RunResult], **extra) -> dict:
    """Serializable digest of a set of runs: their summaries and block reasons."""
    cfg = next(iter(results.values())).cfg
    h, a = cfg.honest, cfg.attack
    return {
        "config": {
            "seed": cfg.seed,
            "ticks": cfg.ticks,
            "crypto": cfg.crypto,
            "capacity": cfg.capacity,
            "honest_agents": h.n_agents,
            "nat_ips": h.n_public_ips,
            "newcomers": h.n_newcomers,
            "attack_start": a.start,
            "sybils": a.n_sybils,
            "attack_rate": a.n_sybils * a.rate,
            "ip_pool": a.ip_pool,
            "attacker_accounts": a.n_humans,
            "attacker_budget_usd": a.budget / 1e6,
            "invalid_share": a.invalid_share,
        },
        "runs": {k: {"name": r.name, "summary": r.summary, "reasons": r.reasons} for k, r in results.items()},
        **extra,
    }


# rendering ------------------------------------------------------------------------
def _pct(v, digits=1):
    return "–" if v is None else f"{100 * v:.{digits}f}%"


def _usd(v, digits=2):
    return "–" if v is None else f"${v:,.{digits}f}"


def _num(v, digits=1):
    return "–" if v is None else f"{v:,.{digits}f}"


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" if i == 0 else "--:" for i in range(len(header))) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def _main(sec: dict) -> str:
    runs = sec["runs"]
    kinds = [k for k in SYSTEMS if k in runs]
    s = {k: runs[k]["summary"] for k in kinds}
    baselines = {"none", "iprl"}

    def row(label, key, fmt, atel_specific=False):
        return [label] + ["–" if atel_specific and k in baselines else fmt(s[k].get(key)) for k in kinds]

    def ledger(k):
        if k in baselines:
            return "–"
        return f"{s[k]['ledger_blocks']} ({'valid' if s[k]['ledger_valid'] else 'INVALID'})"

    rows = [
        ["**1. Honest goodput**"] + [""] * len(kinds),
        row("Honest requests served under attack", "goodput_honest", _pct),
        row("· established agents", "goodput_established", _pct),
        row("· newcomers (join during the attack)", "goodput_newcomer", _pct),
        row("Ticks with honest goodput below 90%", "ticks_below_90pct", lambda v: _num(v, 0)),
        ["**2. Attacker cost**"] + [""] * len(kinds),
        row("Attacker spend", "attacker_spend_usd", _usd),
        row("Cost per attack request delivered", "cost_per_delivered_usd", lambda v: _usd(v, 4)),
        row("Attack requests reaching the service", "attack_reach", _pct),
        row("Sybil identities used", "identities_created", lambda v: _num(v, 0)),
        ["**3. Detection**"] + [""] * len(kinds),
        row("Attack requests stopped at the edge", "attack_blocked", _pct),
        row("Honest requests stopped at the edge", "honest_blocked", _pct),
        row("Mean time to reject a Sybil identity (ticks)", "time_to_ban_mean", _num, True),
        row("Honest agents ever rejected", "honest_ever_banned_pct", lambda v: _num(v) + "%", True),
        row("Honest agents ever demoted from FREE", "honest_demoted_pct", lambda v: _num(v) + "%", True),
        row("Newcomer ticks to reach FREE", "newcomer_ticks_to_free", _num, True),
        ["**4. Overhead and honest cost**"] + [""] * len(kinds),
        row("Mean ATEL header per honest request", "header_bytes_honest", lambda v: f"{_num(v, 0)} B", True),
        row("402 challenges per 1,000 honest requests", "challenges_per_1k_honest", _num, True),
        row("Honest agents' total spend", "honest_spend_usd", _usd, True),
        row("Mean spend per newcomer", "newcomer_spend_usd", lambda v: _usd(v, 3), True),
        ["Ledger blocks sealed (hash chain check)"] + [ledger(k) for k in kinds],
    ]
    c = sec["config"]
    return (
        "## Main scenario: Sybil flood with IP rotation and whitewashing\n\n"
        f"Seed {c['seed']}, {c['ticks']} ticks (1 tick ≈ 1 s), crypto `{c['crypto']}`. {c['honest_agents']} "
        f"established honest agents share {c['nat_ips']} carrier-grade NAT addresses, and {c['newcomers']} "
        f"newcomers join during the attack. From tick {c['attack_start']}, {c['sybils']} Sybil identities send "
        f"≈{c['attack_rate']:,.0f} requests/tick from a pool of {c['ip_pool']:,} IP addresses. The service can "
        f"serve {c['capacity']} requests/tick. The attacker controls {c['attacker_accounts']} registered accounts "
        f"with a ${c['attacker_budget_usd']:,.2f} budget and replaces every rejected identity with a fresh one.\n\n"
        + _table(["Metric"] + [SYSTEM_LABEL[k] for k in kinds], rows)
        + "\n\n![Honest goodput over time](figures/goodput_timeseries.png)\n\n"
        "![The four metric families](figures/metric_comparison.png)\n\n"
        "![Reputation trajectories](figures/reputation_trajectories.png)\n"
    )


def _ml(m: dict) -> str:
    rows = [[
        f"{m['n_train']:,} / {m['n_test']:,}",
        f"{m['precision']:.3f}",
        f"{m['recall']:.3f}",
        f"{m['f1']:.3f}",
        f"{m['roc_auc']:.4f}",
    ]]
    coef = ", ".join(f"{k} {v:+.2f}" for k, v in m["coefficients"].items())
    flagged = ", ".join(f"{k} {100 * v:.1f}%" for k, v in m["flagged_share_by_profile"].items())
    (tn, fp), (fn, tp) = m["confusion_matrix"]
    return (
        "## Reputation model\n\n"
        "Logistic regression on three features per reputation window. It is trained on a separate calibration "
        "run, without any defense, that mixes honest casual and heavy agents with flooding and low-and-slow "
        "attackers. The split is stratified 70/30.\n\n"
        + _table(["Train / test windows", "Precision", "Recall", "F1", "ROC-AUC"], rows)
        + f"\n\nConfusion matrix on the test set: TN {tn}, FP {fp}, FN {fn}, TP {tp}. "
        f"Standardised coefficients: {coef}. Windows flagged per profile: {flagged}.\n\n"
        "![Reputation model](figures/ml_roc.png)\n"
    )


def _overhead(o: dict) -> str:
    headers = _table(
        ["Message", "Header bytes", "% of a 1 KB payload"],
        [[r["message"], f"{r['bytes']}", f"{r['pct_of_payload']:.1f}%"] for r in o["headers"]],
    )
    b = o["benchmark"]
    g, rate = b["gateway_us"], b["gateway_msgs_per_sec_per_core"]
    cpu = _table(
        ["Operation", "Median time", "Throughput per core"],
        [
            ["Ed25519 sign", f"{b['ed25519_sign_us']:.1f} µs", "–"],
            ["Ed25519 verify", f"{b['ed25519_verify_us']:.1f} µs", "–"],
            ["Gateway: FREE-tier message, cached chain", f"{g['free_cached']:.1f} µs", f"{rate['free_cached']:,.0f} msg/s"],
            ["Gateway: PAID-tier message with payment, settled", f"{g['paid_cached']:.1f} µs",
             f"{rate['paid_cached']:,.0f} msg/s"],
            ["Gateway: first contact, 2-link chain", f"{g['first_contact_2_links']:.1f} µs",
             f"{rate['first_contact_2_links']:,.0f} msg/s"],
            ["Client: build and sign a paid message", f"{b['client_sign_paid_message_us']:.1f} µs", "–"],
            ["Baseline: per-IP token bucket", f"{b['ip_rate_limit_us']:.2f} µs", "–"],
        ],
    )
    return (
        "## Protocol overhead\n\n"
        "Header sizes are exact. The ATEL header replaces nothing: it is added to each request. Most traffic uses "
        "the cached-chain form.\n\n"
        + headers
        + f"\n\nGateway CPU per message, with real Ed25519, in single-threaded Python on {b['machine']}:\n\n"
        + cpu
        + "\n"
    )


def _sweep_ip(rows: list[dict]) -> str:
    pools = sorted({r["ip_pool"] for r in rows})
    table = []
    for kind in SYSTEMS:
        table.append([SYSTEM_LABEL[kind]] + [
            _pct(next(r["goodput"] for r in rows if r["ip_pool"] == p and r["defense"] == kind), 0) for p in pools
        ])
    return (
        "## Sweep: attacker IP pool size\n\nHonest goodput under attack as the attacker rotates through more source "
        "addresses.\n\n"
        + _table(["Defense"] + [f"{p:,} IP{'s' if p != 1 else ''}" for p in pools], table)
        + "\n\n![IP pool sweep](figures/sweep_ip_pool.png)\n"
    )


def _sweep_budget(sec: dict) -> str:
    rows = [
        [
            _usd(r["budget_usd"], 0),
            _usd(r["attacker_spend_usd"]),
            f"{r['attack_served']:,}",
            "–" if r["budget_exhausted_at"] is None else f"tick {r['budget_exhausted_at']}",
            _pct(r["goodput_established"]),
            _pct(r["goodput_newcomer"]),
        ]
        for r in sec["rows"]
    ]
    return (
        "## Sweep: attacker budget (ATEL)\n\n"
        + _table(
            ["Budget", "Spent", "Attack requests served", "Budget exhausted", "Established goodput",
             "Newcomer goodput"],
            rows,
        )
        + f"\n\nFor reference, honest goodput with no defense is {_pct(sec['no_defense_goodput'])}.\n\n"
        "![Budget sweep](figures/sweep_budget.png)\n"
    )


def _ablation(sec: dict) -> str:
    rows = []
    for name, run in sec["runs"].items():
        s = run["summary"]
        rows.append([
            name,
            _pct(s["goodput_honest"]),
            _pct(s["goodput_established"]),
            _num(s["ticks_below_90pct"], 0),
            _pct(s["attack_reach"]),
            _usd(s["attacker_spend_usd"]),
            _usd(s["honest_spend_usd"]),
        ])
    return (
        "## Ablation\n\nThe main scenario with one ATEL mechanism switched off at a time.\n\n"
        + _table(
            ["Variant", "Honest goodput", "Established", "Ticks < 90%", "Attack reaching service",
             "Attacker spend", "Honest spend"],
            rows,
        )
        + "\n\n![Ablation](figures/ablation.png)\n"
    )


def _farming(sec: dict) -> str:
    runs = sec["runs"]
    kinds = [k for k in SYSTEMS if k in runs]
    rows = [
        [SYSTEM_LABEL[k], _pct(runs[k]["summary"]["goodput_honest"]), _num(runs[k]["summary"]["ticks_below_90pct"], 0)]
        for k in kinds
    ]
    s = runs["atel"]["summary"]
    return (
        "## Reputation farming (sleeper Sybils)\n\n"
        f"Sleeper identities behave honestly from tick 0, earn the FREE tier, then flood at tick "
        f"{sec['strike']}.\n\n"
        + _table(["Defense", "Honest goodput after the strike", "Ticks < 90%"], rows)
        + f"\n\nUnder ATEL, {_num(s.get('sleepers_free_at_strike_pct'), 0)}% of sleepers were FREE at the "
        f"strike. They were demoted {_num(s.get('sleeper_demotion_delay'))} ticks after it and rejected after "
        f"{_num(s.get('sleeper_ban_delay'))} ticks. Farming cost the attacker {_usd(s.get('farming_cost_usd'))} "
        "before the strike.\n\n![Farming](figures/farming_timeseries.png)\n"
    )


def _violations(sec: dict) -> str:
    run = sec["runs"]["atel"]
    matrix = run["reasons"].get("violations", {})
    rows = [[kind, ", ".join(f"{o} ({n:,})" for o, n in outcomes.items())] for kind, outcomes in matrix.items()]
    s = run["summary"]
    share = sec["config"].get("invalid_share", 0.3)
    diff = s.get("victim_score_max_abs_diff", 0) or 0
    same = "identical to" if diff == 0 else f"within {diff:.2g} of"
    return (
        "## Credential abuse (delegation violations)\n\n"
        f"{share:.0%} of attack messages carry invalid credentials. {s['violations_blocked_pct']:.1f}% of "
        f"{s['violations_sent']:,} were blocked:\n\n"
        + _table(["Violation", "Gateway outcome (count)"], rows)
        + f"\n\nImpersonation targeted {s.get('impersonated_victims', 0)} honest agents. "
        f"{s.get('victims_demoted_only_with_forgeries', 0)} of them were demoted only in this run. The final "
        f"reputation of the others is {same} the run without forgeries.\n\n"
        "![Violations](figures/violations.png)\n"
    )


SECTIONS = (
    ("main", "compare", _main),
    ("ml", "train", _ml),
    ("overhead", "overhead", _overhead),
    ("sweep_ip", "sweep", lambda sec: _sweep_ip(sec["rows"])),
    ("sweep_budget", "sweep", _sweep_budget),
    ("ablation", "ablation", _ablation),
    ("farming", "farming", _farming),
    ("violations", "violations", _violations),
)


def render(summary: dict) -> str:
    parts = [
        "# ATEL simulation results\n",
        "Generated by `python -m atel.sim`. Each section can be regenerated by its subcommand. "
        "All values are deterministic for a given seed.\n",
    ]
    for key, command, fn in SECTIONS:
        if key not in summary:
            continue
        try:
            parts.append(fn(summary[key]))
        except (KeyError, TypeError, ValueError):  # written by an older version of this code
            parts.append(f"## {key}\n\nThis section is out of date. Regenerate it with "
                         f"`python -m atel.sim {command}`.\n")
    return "\n".join(parts)
