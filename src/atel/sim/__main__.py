"""Command line: ``python -m atel.sim [command] [--quick] [--seed N] [--out DIR] [--crypto MODE]``.

Commands:
  all         everything below, in order (default)
  train       fit the reputation model on calibration traffic
  compare     main scenario under no defense, IP rate limiting and ATEL
  sweep       attacker IP-pool and budget sweeps
  ablation    ATEL with one mechanism switched off at a time
  farming     sleeper Sybils that farm reputation, then strike
  violations  forged, replayed and out-of-policy credentials
  overhead    header sizes and gateway CPU cost with real Ed25519

With ``--crypto auto`` (default), the main comparison and the violations scenario use
real Ed25519 and the sweeps use the fast simulation-only primitive. Both give identical
results, because signatures only ever decide valid or invalid.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from . import experiments as ex
from . import plots, report
from .config import SimConfig, quick
from .engine import DEFENSES, compare, simulate
from .overhead import benchmark, header_table
from .train import load_or_train, train_and_save

COMMANDS = ("all", "train", "compare", "sweep", "ablation", "farming", "violations", "overhead")


def _cfg(args, heavy: bool) -> SimConfig:
    cfg = SimConfig(seed=args.seed)
    if args.quick:
        cfg = quick(cfg)
    crypto = args.crypto
    if crypto == "auto":
        crypto = "ed25519" if heavy and not args.quick else "fast"
    return cfg.updated(crypto=crypto)


def _log(msg: str) -> None:
    print(msg, flush=True)


def cmd_train(args, out: Path, figs: Path):
    _, metrics = train_and_save(_cfg(args, heavy=False), out)
    plots.save(plots.ml(metrics), figs / "ml_roc.png")
    report.update(out, "ml", metrics)
    _log(f"  model: AUC {metrics['roc_auc']:.4f}, precision {metrics['precision']:.3f}, recall {metrics['recall']:.3f}")


def cmd_compare(args, out: Path, figs: Path, model):
    cfg = _cfg(args, heavy=True)
    results = compare(cfg, model)
    plots.save(
        plots.goodput_timeseries(
            results,
            title="ATEL keeps honest agents served during a Sybil flood",
            subtitle=f"Honest requests served per tick, 5-tick average. With {cfg.attack.ip_pool:,} rotating IPs "
            "the IP limit tracks No defense.",
            event=(cfg.attack.start, "Attack starts"),
        ),
        figs / "goodput_timeseries.png",
    )
    plots.save(plots.metric_comparison(results), figs / "metric_comparison.png")
    plots.save(plots.reputation(results["atel"]), figs / "reputation_trajectories.png")
    report.update(out, "main", report.run_section(results))
    for kind in DEFENSES:
        s = results[kind].summary
        _log(f"  {results[kind].name:14s} honest goodput {s['goodput_honest']:6.1%}   attack reach "
             f"{s['attack_reach']:6.1%}   attacker spend ${s['attacker_spend_usd']:.2f}")
    return results


def cmd_sweep(args, out: Path, figs: Path, model):
    cfg = _cfg(args, heavy=False)
    rows = ex.run_sweep_ip(cfg, model)
    plots.save(plots.sweep_ip(rows), figs / "sweep_ip_pool.png")
    report.update(out, "sweep_ip", {"rows": rows})
    budget_rows = ex.run_sweep_budget(cfg, model)
    none_goodput = simulate(cfg, "none").summary["goodput_honest"]
    saturated = max(r["attacker_spend_usd"] for r in budget_rows)
    plots.save(
        plots.sweep_budget(budget_rows, none_goodput, f"the paid lane saturates at about ${saturated:.2f}"),
        figs / "sweep_budget.png",
    )
    report.update(out, "sweep_budget", {"rows": budget_rows, "no_defense_goodput": none_goodput})
    _log(f"  IP sweep: {len(rows)} runs; budget sweep: {len(budget_rows)} runs (saturation ${saturated:.2f})")


def cmd_ablation(args, out: Path, figs: Path, model):
    results = ex.run_ablation(_cfg(args, heavy=False), model)
    plots.save(plots.ablation(results), figs / "ablation.png")
    report.update(out, "ablation", report.run_section(results))
    for name, r in results.items():
        _log(f"  {name:24s} honest goodput {r.summary['goodput_honest']:6.1%}")


def cmd_farming(args, out: Path, figs: Path, model):
    cfg = _cfg(args, heavy=False)
    results = ex.run_farming(cfg, model)
    plots.save(plots.farming(results), figs / "farming_timeseries.png")
    strike = results["atel"].cfg.attack.start
    report.update(out, "farming", report.run_section(results, strike=strike))
    s = results["atel"].summary
    _log(f"  ATEL demoted sleepers {s['sleeper_demotion_delay']:.0f} ticks after the strike; "
         f"farming cost ${s['farming_cost_usd']:.2f}")


def cmd_violations(args, out: Path, figs: Path, model, reference=None):
    cfg = _cfg(args, heavy=True)
    if reference is not None and reference.cfg != cfg:
        reference = None
    result = ex.run_violations(cfg, model, reference)
    plots.save(plots.violations(result), figs / "violations.png")
    report.update(out, "violations", report.run_section({"atel": result}))
    s = result.summary
    _log(f"  {s['violations_sent']:,} invalid messages, {s['violations_blocked_pct']:.1f}% blocked")


def cmd_overhead(args, out: Path, figs: Path):
    data = {"headers": header_table(SimConfig().payload_bytes), "benchmark": benchmark(n=500 if args.quick else 3000)}
    report.update(out, "overhead", data)
    g = data["benchmark"]["gateway_us"]
    _log(f"  gateway µs/msg: FREE {g['free_cached']:.0f}, PAID {g['paid_cached']:.0f}, "
         f"first contact {g['first_contact_2_links']:.0f}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m atel.sim", description=__doc__.split("\n\n")[0])
    parser.add_argument("command", nargs="?", default="all", choices=COMMANDS)
    parser.add_argument("--quick", action="store_true", help="half-size scenario for fast iteration")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--crypto", choices=("auto", "fast", "ed25519"), default="auto")
    args = parser.parse_args(argv)

    out, figs = args.out, args.out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    if args.command == "all":  # everything is regenerated, so start from a clean summary
        (out / "summary.json").unlink(missing_ok=True)
    start = time.time()

    def step(name, fn, *a):
        t0 = time.time()
        _log(f"[{name}]")
        value = fn(*a)
        _log(f"  done in {time.time() - t0:.1f}s")
        return value

    if args.command in ("all", "train"):
        step("train", cmd_train, args, out, figs)
    if args.command == "train":
        return 0
    if args.command != "overhead":
        model = load_or_train(_cfg(args, heavy=False), out)
    main_results = None
    if args.command in ("all", "compare"):
        main_results = step("compare", cmd_compare, args, out, figs, model)
    if args.command in ("all", "violations"):
        step("violations", cmd_violations, args, out, figs, model, main_results["atel"] if main_results else None)
    if args.command in ("all", "sweep"):
        step("sweep", cmd_sweep, args, out, figs, model)
    if args.command in ("all", "ablation"):
        step("ablation", cmd_ablation, args, out, figs, model)
    if args.command in ("all", "farming"):
        step("farming", cmd_farming, args, out, figs, model)
    if args.command in ("all", "overhead"):
        step("overhead", cmd_overhead, args, out, figs)
    _log(f"Results in {out}/summary.md ({time.time() - start:.0f}s total)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
