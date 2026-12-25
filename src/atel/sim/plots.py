"""Static figures (PNG) for the report.

Color jobs:
* systems (ATEL / No defense / IP rate limit): categorical slots 1-3, validated all-pairs;
* agent classes (honest / newcomer / attacker): categorical slots 6-8, validated all-pairs;
* thresholds and events: dashed reference lines in secondary ink, each named on the chart.
Orange and aqua sit below 3:1 contrast on white, so every system chart carries direct
labels; the full numbers are also in ``summary.md``.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import BoxStyle, FancyBboxPatch, Rectangle  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from .metrics import RunResult  # noqa: E402

SURFACE = "#ffffff"
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

SYSTEMS = ("atel", "none", "iprl")
SYSTEM_LABEL = {"atel": "ATEL", "none": "No defense", "iprl": "IP rate limit"}
SYSTEM_COLOR = {"atel": "#257de0", "none": "#f47230", "iprl": "#00b894"}
CLASS_LABEL = {"honest": "Honest agent", "newcomer": "Newcomer (honest)", "attacker": "Sybil identity"}
CLASS_COLOR = {"honest": "#008a17", "newcomer": "#6a4ce2", "attacker": "#ec4647"}

PX = 1 / 96  # one CSS pixel in inches
LINE_W = 1.5  # points (2px)
REF_W = 1.1  # points (1.5px)
MARKER = 6  # points diameter (8px)

PCT = FuncFormatter(lambda v, _: f"{v:.0%}")


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 9,
            "text.color": INK,
            "axes.labelcolor": INK2,
            "axes.titlecolor": INK,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.75,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "xtick.major.pad": 4,
            "ytick.major.pad": 4,
            "grid.color": GRID,
            "grid.linewidth": 0.75,
            "grid.linestyle": "-",
            "legend.frameon": False,
            "legend.fontsize": 8.5,
            "legend.labelcolor": INK2,
            "lines.solid_capstyle": "round",
            "lines.solid_joinstyle": "round",
            "text.parse_math": False,  # dollar amounts are text, not math
        }
    )


def _figure(width: float, height: float, rows: int = 1, cols: int = 1, **adjust):
    _style()
    fig, axes = plt.subplots(rows, cols, figsize=(width, height), squeeze=False)
    fig.subplots_adjust(**{"left": 0.08, "right": 0.97, "top": 0.86, "bottom": 0.12, **adjust})
    return fig, axes


def _title(fig, title: str, subtitle: str | None = None) -> None:
    fig.text(0.015, 0.975, title, ha="left", va="top", fontsize=12, fontweight="bold", color=INK)
    if subtitle:
        fig.text(0.015, 0.925, subtitle, ha="left", va="top", fontsize=9, color=INK2)


def _ygrid(ax) -> None:
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)


def _ref_vline(ax, x: float, label: str, *, y: float = 1.0, ha: str = "left") -> None:
    ax.axvline(x, color=INK2, lw=REF_W, ls=(0, (4.5, 3)), zorder=1)
    offset = 3 if ha == "left" else -3
    ax.annotate(
        label,
        (x, y),
        xycoords=("data", "axes fraction"),
        xytext=(offset, -2),
        textcoords="offset points",
        ha=ha,
        va="top",
        fontsize=8,
        color=INK2,
    )


def _ref_hline(ax, y: float, label: str, *, x: float = 1.0, ha: str = "right", va: str = "bottom") -> None:
    ax.axhline(y, color=INK2, lw=REF_W, ls=(0, (4.5, 3)), zorder=1)
    ax.annotate(
        label,
        (x, y),
        xycoords=("axes fraction", "data"),
        xytext=(0, 3 if va == "bottom" else -3),
        textcoords="offset points",
        ha=ha,
        va=va,
        fontsize=8,
        color=INK2,
    )


def _end_label(ax, x: float, y: float, text: str, *, dy: float = 0, ha: str = "left") -> None:
    ax.annotate(
        text, (x, y), xytext=(4 if ha == "left" else -4, dy), textcoords="offset points",
        ha=ha, va="center", fontsize=8.5, color=INK,
    )


def _smooth(values: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return values
    v = np.where(np.isnan(values), 1.0, values)  # no demand counts as fully served
    kernel = np.ones(k) / k
    padded = np.concatenate([np.full(k - 1, v[0]), v])
    return np.convolve(padded, kernel, mode="valid")


def _hbars(ax, labels, values, colors, *, fmt, xmax: float | None = None, bar_px: float = 18) -> None:
    """Horizontal bars: thin, rounded 4px data end, square at the baseline, value at the tip."""
    n = len(values)
    xmax = xmax if xmax is not None else (max(values) if max(values) > 0 else 1.0)
    ax.set_xlim(0, xmax * 1.28)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_yticks(range(n), labels)
    ax.tick_params(axis="y", colors=INK, labelsize=9)
    ax.set_xticks([])
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.axvline(0, color=AXIS, lw=0.75)

    fig = ax.figure
    pos = ax.get_position()
    in_per_x = pos.width * fig.get_figwidth() / (xmax * 1.28)
    in_per_y = pos.height * fig.get_figheight() / n
    height = min(bar_px * PX / in_per_y, 0.7)
    for i, (value, color) in enumerate(zip(values, colors)):
        if value > 0:
            r = min(4 * PX / in_per_x, value / 2)
            box = BoxStyle.Round(pad=0, rounding_size=r)
            ax.add_patch(
                FancyBboxPatch(
                    (0, i - height / 2), value, height, boxstyle=box,
                    mutation_aspect=in_per_x / in_per_y, fc=color, ec="none", lw=0,
                )
            )
            ax.add_patch(Rectangle((0, i - height / 2), min(value, r), height, fc=color, ec="none", lw=0))
        ax.annotate(fmt(value), (max(value, 0), i), xytext=(5, 0), textcoords="offset points",
                    va="center", ha="left", fontsize=9, color=INK)


def _system_legend(ax, kinds, loc="lower left", **kw) -> None:
    handles = [plt.Line2D([], [], color=SYSTEM_COLOR[k], lw=LINE_W * 1.4) for k in kinds]
    ax.legend(handles, [SYSTEM_LABEL[k] for k in kinds], loc=loc, ncols=len(kinds), handlelength=1.6, **kw)


# ---------------------------------------------------------------------------------
def goodput_timeseries(results: dict[str, RunResult], *, title: str, subtitle: str, event: tuple[int, str],
                       smooth: int = 5):
    fig, axes = _figure(8, 4.2, bottom=0.13, top=0.80, right=0.86)
    ax = axes[0, 0]
    _ygrid(ax)
    T = next(iter(results.values())).cfg.ticks
    t = np.arange(T)
    ends = {}
    for kind in SYSTEMS:
        if kind not in results:
            continue
        g = _smooth(results[kind].goodput_series(), smooth)
        ax.plot(t, g, color=SYSTEM_COLOR[kind], lw=LINE_W, zorder=3)
        ends[kind] = g[-1]
    ax.set_xlim(0, T)
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(PCT)
    ax.set_xlabel("Time (ticks, 1 tick is about 1 s)")
    ax.set_ylabel("Honest requests served")
    _ref_vline(ax, event[0], event[1], y=0.12)
    # Names at the right edge; the two baselines nearly coincide, so their labels are offset.
    order = sorted(ends, key=lambda k: -ends[k])
    for rank, kind in enumerate(order):
        dy = 0 if rank == 0 else (6 if rank == 1 else -6)
        _end_label(ax, T, ends[kind], SYSTEM_LABEL[kind], dy=dy)
    _system_legend(ax, [k for k in SYSTEMS if k in results], loc="upper left", bbox_to_anchor=(0, 1.12))
    _title(fig, title, subtitle)
    return fig


def metric_comparison(results: dict[str, RunResult]):
    fig, axes = _figure(8, 4.6, 2, 2, left=0.13, right=0.95, top=0.80, bottom=0.04, hspace=0.55, wspace=0.55)
    kinds = [k for k in SYSTEMS if k in results]
    labels = [SYSTEM_LABEL[k] for k in kinds]
    colors = [SYSTEM_COLOR[k] for k in kinds]
    s = {k: results[k].summary for k in kinds}
    panels = [
        ("1. Honest goodput under attack", [s[k]["goodput_honest"] for k in kinds], lambda v: f"{v:.0%}", 1.0),
        ("2. Attacker spend", [s[k]["attacker_spend_usd"] for k in kinds], lambda v: f"${v:,.2f}", None),
        ("3. Attack requests stopped at the edge", [s[k]["attack_blocked"] for k in kinds],
         lambda v: f"{v:.0%}", 1.0),
        ("4. ATEL header per honest request", [np.nan_to_num(s[k]["header_bytes_honest"]) for k in kinds],
         lambda v: f"{v:,.0f} B", None),
    ]
    for ax, (name, values, fmt, xmax) in zip(axes.flat, panels):
        _hbars(ax, labels, values, colors, fmt=fmt, xmax=xmax)
        ax.set_title(name, pad=8)
    _title(fig, "Four ways to compare the defenses", "Main scenario: Sybil flood with IP rotation and whitewashing, "
           "attack from tick 60 to 300")
    return fig


def sweep_ip(rows: list[dict]):
    fig, axes = _figure(8, 4.2, bottom=0.14, top=0.80, right=0.95)
    ax = axes[0, 0]
    _ygrid(ax)
    pools = sorted({r["ip_pool"] for r in rows})
    for kind in SYSTEMS:
        ys = [next(r["goodput"] for r in rows if r["ip_pool"] == p and r["defense"] == kind) for p in pools]
        ax.plot(pools, ys, color=SYSTEM_COLOR[kind], lw=LINE_W, marker="o", ms=MARKER, mec=SURFACE, mew=1.5,
                zorder=3)
        if kind == "atel":
            _end_label(ax, pools[-1], ys[-1], "ATEL", dy=10, ha="right")
        elif kind == "iprl":
            _end_label(ax, pools[-1], ys[-1], "IP rate limit", dy=10, ha="right")
        else:
            _end_label(ax, pools[0], ys[0], "No defense", dy=-10)
    ax.set_xscale("log")
    ax.set_xticks(pools, [f"{p:,}" for p in pools])
    ax.minorticks_off()
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(PCT)
    ax.set_xlabel("Source IP addresses the attacker rotates through (log scale)")
    ax.set_ylabel("Honest goodput under attack")
    _system_legend(ax, SYSTEMS, loc="upper left", bbox_to_anchor=(0, 1.12))
    _title(fig, "IP rate limiting fails once the attacker has a few dozen addresses",
           "Same flood (about 300 req/tick); the limiter allows 12 req/tick per IP. ATEL does not look at IPs.")
    return fig


def _budget_axis(ax, budgets) -> None:
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xticks(budgets, [f"${b:,.0f}" for b in budgets])
    ax.minorticks_off()
    ax.set_xlim(-0.1, max(budgets) * 1.3)
    ax.set_xlabel("Attacker budget (symmetric log scale)")


def sweep_budget(rows: list[dict], no_defense_goodput: float, saturation_note: str = ""):
    fig, axes = _figure(8, 4.0, 1, 2, bottom=0.16, top=0.76, wspace=0.3, left=0.08, right=0.97)
    budgets = [r["budget_usd"] for r in rows]

    ax = axes[0, 0]
    _ygrid(ax)
    spend = [r["attacker_spend_usd"] for r in rows]
    ax.plot(budgets, budgets, color=INK2, lw=REF_W, ls=(0, (4.5, 3)), zorder=1)
    ax.annotate("Whole budget spent", (budgets[-2], budgets[-2]), xytext=(-6, 2), textcoords="offset points",
                ha="right", va="bottom", fontsize=8, color=INK2)
    ax.plot(budgets, spend, color=SYSTEM_COLOR["atel"], lw=LINE_W, marker="o", ms=MARKER, mec=SURFACE, mew=1.5,
            zorder=3)
    _end_label(ax, budgets[-1], spend[-1], f"Spent ${spend[-1]:.2f}", dy=-12, ha="right")
    _budget_axis(ax, budgets)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_yticks(budgets, [f"${b:,.0f}" for b in budgets])
    ax.yaxis.set_minor_locator(plt.NullLocator())
    ax.set_ylim(-0.1, max(budgets) * 1.3)
    ax.set_title("What the attacker manages to spend", pad=8)

    ax = axes[0, 1]
    _ygrid(ax)
    for key, cls in (("goodput_established", "honest"), ("goodput_newcomer", "newcomer")):
        ys = [r[key] for r in rows]
        ax.plot(budgets, ys, color=CLASS_COLOR[cls], lw=LINE_W, marker="o", ms=MARKER, mec=SURFACE, mew=1.5,
                zorder=3)
    _ref_hline(ax, no_defense_goodput, f"No defense: {no_defense_goodput:.0%}", va="bottom")
    _budget_axis(ax, budgets)
    ax.set_ylim(0, 1.08)
    ax.yaxis.set_major_formatter(PCT)
    ax.set_title("Honest goodput under attack (ATEL)", pad=8)
    handles = [plt.Line2D([], [], color=CLASS_COLOR[c], lw=LINE_W * 1.4) for c in ("honest", "newcomer")]
    ax.legend(handles, ["Established agents", "Newcomers"], loc="center right")
    _title(fig, "More money buys only spare capacity, at $0.001 per request",
           "Paid traffic is served after trusted traffic, so established agents keep their goodput"
           + (f"; {saturation_note}" if saturation_note else ""))
    return fig


def ablation(results: dict[str, RunResult], smooth: int = 5):
    fig, axes = _figure(8, 5.4, 2, 2, top=0.76, bottom=0.09, hspace=0.75, wspace=0.18, left=0.08, right=0.97)
    budget = next(iter(results.values())).cfg.attack.budget / 1e6
    for ax, (name, r) in zip(axes.flat, results.items()):
        _ygrid(ax)
        g = _smooth(r.goodput_series(), smooth)
        T = r.cfg.ticks
        ax.plot(np.arange(T), g, color=SYSTEM_COLOR["atel"], lw=LINE_W, zorder=3)
        ax.axvline(r.cfg.attack.start, color=INK2, lw=REF_W, ls=(0, (4.5, 3)), zorder=1)
        ax.set_xlim(0, T)
        ax.set_ylim(0, 1.08)
        ax.yaxis.set_major_formatter(PCT)
        ax.set_yticks([0, 0.5, 1.0])
        s = r.summary
        ax.set_title(name, pad=20)
        ax.annotate(
            f"Goodput {s['goodput_honest']:.0%}, attacker paid ${s['attacker_spend_usd']:.2f}"
            f", honest paid ${s['honest_spend_usd']:.2f}",
            (0, 1), xycoords="axes fraction", xytext=(0, 6), textcoords="offset points",
            fontsize=7.5, color=INK2, va="bottom",
        )
    for ax in axes[1]:
        ax.set_xlabel("Time (ticks)")
    _title(fig, "Ablation: which ATEL mechanism does what",
           f"Honest goodput over time (5-tick average); dashed line = attack starts. Same attack, "
           f"${budget:,.2f} attacker budget.")
    return fig


def _zone_labels(ax, a) -> None:
    """Tier zones named in the right margin, with their thresholds."""
    for text, y in (
        (f"FREE ≥ {a.free_threshold:.2f}", (a.free_threshold + 1) / 2),
        ("PAID", (a.free_threshold + a.reject_threshold) / 2),
        (f"REJECT < {a.reject_threshold:.2f}", a.reject_threshold / 2),
    ):
        ax.annotate(text, (1, y), xycoords=("axes fraction", "data"), xytext=(6, 0), textcoords="offset points",
                    va="center", color=INK2, fontsize=8.5)
    for y in (a.free_threshold, a.reject_threshold):
        ax.axhline(y, color=INK2, lw=REF_W, ls=(0, (4.5, 3)), zorder=1)


def farming(results: dict[str, RunResult], smooth: int = 3):
    fig, axes = _figure(8, 6.2, 2, 1, top=0.83, bottom=0.09, hspace=0.45, right=0.83)
    any_r = next(iter(results.values()))
    T, strike = any_r.cfg.ticks, any_r.cfg.attack.start

    ax = axes[0, 0]
    _ygrid(ax)
    for kind in SYSTEMS:
        if kind in results:
            g = _smooth(results[kind].goodput_series(), smooth)
            ax.plot(np.arange(T), g, color=SYSTEM_COLOR[kind], lw=LINE_W, zorder=3)
            _end_label(ax, T, g[-1], SYSTEM_LABEL[kind], dy={"atel": 0, "none": 6, "iprl": -6}[kind])
    _ref_vline(ax, strike, "Sleepers strike", y=0.55, ha="right")
    ax.set_xlim(0, T)
    ax.set_ylim(0, 1.08)
    ax.yaxis.set_major_formatter(PCT)
    ax.set_ylabel("Honest requests served")
    ax.set_title("Honest goodput", pad=8)

    ax = axes[1, 0]
    _ygrid(ax)
    atel = results["atel"]
    a = atel.cfg.atel
    ax.axhspan(a.reject_threshold, a.free_threshold, color=GRID, alpha=0.35, lw=0, zorder=0)
    for key, tr in atel.traces.items():
        cls = "attacker" if tr["kind"] == "attacker" else "honest"
        if tr["kind"] == "attacker" and tr["profile"] != "sleeper":
            continue
        if tr["kind"] == "newcomer":
            continue
        ax.plot(tr["ticks"], tr["scores"], color=CLASS_COLOR[cls], lw=LINE_W * 0.9, alpha=0.9, zorder=3)
    _zone_labels(ax, a)
    ax.axvline(strike, color=INK2, lw=REF_W, ls=(0, (4.5, 3)), zorder=1)
    ax.set_xlim(0, T)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Reputation score")
    ax.set_xlabel("Time (ticks)")
    ax.set_title("ATEL reputation: established honest agents vs sleeper Sybils", pad=8)
    handles = [plt.Line2D([], [], color=CLASS_COLOR[c], lw=LINE_W * 1.4) for c in ("honest", "attacker")]
    ax.legend(handles, ["Honest agent", "Sleeper Sybil"], loc="lower left", ncols=2)
    s = atel.summary
    _title(
        fig,
        "Reputation farming buys one window of free flooding",
        f"Sleepers behave honestly from tick 0, reach FREE, then flood at tick {strike}. ATEL demotes them "
        f"{s.get('sleeper_demotion_delay', float('nan')):.0f} ticks later; farming cost ${s.get('farming_cost_usd', 0):.2f}.",
    )
    return fig


def reputation(result: RunResult):
    fig, axes = _figure(8, 4.4, bottom=0.12, top=0.80, right=0.84)
    ax = axes[0, 0]
    _ygrid(ax)
    a, T = result.cfg.atel, result.cfg.ticks
    ax.axhspan(a.reject_threshold, a.free_threshold, color=GRID, alpha=0.35, lw=0, zorder=0)
    for tr in result.traces.values():
        color = CLASS_COLOR[tr["kind"]]
        ax.plot(tr["ticks"], tr["scores"], color=color, lw=LINE_W * 0.9, zorder=3)
        if tr["kind"] == "attacker" and tr["banned_at"] is not None:
            ax.plot(tr["ticks"][-1], tr["scores"][-1], "o", color=color, ms=MARKER, mec=SURFACE, mew=1.5, zorder=4)
    _zone_labels(ax, a)
    _ref_vline(ax, result.cfg.attack.start, "Attack starts", y=0.12)
    ax.set_xlim(0, T)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Time (ticks)")
    ax.set_ylabel("Reputation score")
    handles = [plt.Line2D([], [], color=CLASS_COLOR[c], lw=LINE_W * 1.4) for c in ("honest", "newcomer", "attacker")]
    ax.legend(handles, [CLASS_LABEL[c] for c in ("honest", "newcomer", "attacker")], loc="upper left",
              bbox_to_anchor=(0, 1.12), ncols=3)
    s = result.summary
    _title(fig, "Reputation rises with good behaviour and falls with suspicious behaviour",
           f"New identities start at {a.init_score:.2f} (PAID). Sybils are rejected after "
           f"{s['time_to_ban_mean']:.0f} ticks on average (dots), then replaced by fresh, paying identities.")
    return fig


def ml(metrics: dict):
    fig, axes = _figure(8, 3.9, 1, 2, bottom=0.15, top=0.76, wspace=0.6, left=0.08, right=0.94)
    ax = axes[0, 0]
    _ygrid(ax)
    ax.plot([0, 1], [0, 1], color=INK2, lw=REF_W, ls=(0, (4.5, 3)), zorder=1)
    ax.annotate("Chance", (0.62, 0.55), fontsize=8, color=INK2, rotation=0)
    ax.plot(metrics["roc"]["fpr"], metrics["roc"]["tpr"], color=SYSTEM_COLOR["atel"], lw=LINE_W, zorder=3)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.xaxis.set_major_formatter(PCT)
    ax.yaxis.set_major_formatter(PCT)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(f"ROC on held-out windows, AUC {metrics['roc_auc']:.3f}", pad=8)

    ax = axes[0, 1]
    share = metrics["flagged_share_by_profile"]
    order = [p for p in ("casual", "power", "stealthy", "flood") if p in share]
    names = {"casual": "Honest, casual", "power": "Honest, heavy", "stealthy": "Attacker, low-and-slow",
             "flood": "Attacker, flooding"}
    colors = [CLASS_COLOR["attacker" if p in ("stealthy", "flood") else "honest"] for p in order]
    _hbars(ax, [names[p] for p in order], [share[p] for p in order], colors, fmt=lambda v: f"{v:.0%}", xmax=1.0)
    ax.set_title("Windows flagged as malicious (p ≥ 0.5)", pad=8)
    _title(fig, "The reputation model: logistic regression on three behavioural features",
           f"Request rate, target diversity, failure rate. Precision {metrics['precision']:.3f}, "
           f"recall {metrics['recall']:.3f}, F1 {metrics['f1']:.3f} on {metrics['n_test']:,} test windows")
    return fig


def violations(result: RunResult):
    matrix = result.reasons.get("violations", {})
    names = {
        "impersonation": "Impersonation (forged signature)",
        "replay": "Replay of a captured message",
        "forged_chain": "Forged delegation from a real human",
        "expired": "Expired delegation",
        "scope_escalation": "Sub-agent widens its scope",
        "unregistered_root": "Self-made, unregistered root",
    }
    kinds = [k for k in names if k in matrix]
    blocked = [sum(n for outcome, n in matrix[k].items() if outcome != "admitted") for k in kinds]
    total = [sum(matrix[k].values()) for k in kinds]
    fig, axes = _figure(8, 3.6, left=0.34, right=0.90, top=0.78, bottom=0.06)
    ax = axes[0, 0]
    _hbars(ax, [names[k] for k in kinds], blocked, [SYSTEM_COLOR["atel"]] * len(kinds),
           fmt=lambda v: f"{v:,.0f} blocked", xmax=max(total))
    for i, k in enumerate(kinds):
        reason = ", ".join(o for o in matrix[k] if o != "admitted")
        ax.annotate(reason, (0, i), xytext=(0, -11), textcoords="offset points", fontsize=7.5, color=INK2,
                    va="top", ha="left", annotation_clip=False)
    s = result.summary
    _title(fig, f"Credential abuse is stopped at the edge: {s['violations_blocked_pct']:.0f}% of "
           f"{s['violations_sent']:,} invalid messages blocked",
           "Grey text: the gateway check that caught it. Impersonation never touched a victim's reputation.")
    return fig


def save(fig, path) -> None:
    fig.savefig(path, dpi=200)
    plt.close(fig)
