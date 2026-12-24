"""Interactive ATEL dashboard.

Run from the project root:  streamlit run dashboard/app.py

Every change in the sidebar re-runs the same scenario under all three defenses
(no defense, IP rate limiting, ATEL), with identical honest traffic for a given seed.
The dashboard uses the fast simulation-only signature primitive; results are
identical to runs with real Ed25519 (see tests/test_sim_smoke.py).
"""

from __future__ import annotations

from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from atel.reputation import ReputationModel
from atel.sim.config import SimConfig, farming_config, violations_config
from atel.sim.engine import simulate
from atel.sim.train import train_model

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "results" / "model.json"

SURFACE, INK, INK2, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SYSTEMS = {"atel": "ATEL", "none": "No defense", "iprl": "IP rate limit"}
SYSTEM_COLORS = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1-3 (validated all-pairs)
CLASSES = ["Honest agent", "Newcomer (honest)", "Sybil identity"]
CLASS_COLORS = ["#008a17", "#6a4ce2", "#ec4647"]  # categorical slots 6-8 (validated all-pairs)
TIERS = ["FREE", "PAID", "REJECT", "Invalid credentials"]
TIER_COLORS = ["#0f4a96", "#257de0", "#84b9f3", "#c2c2c2"]  # ordinal blue ramp (validated) + neutral
SCENARIOS = ("Sybil flood", "Reputation farming", "Credential abuse")
SMOOTH = 5

st.set_page_config(page_title="ATEL simulation", layout="wide")


# --- simulation ---------------------------------------------------------------------
@st.cache_resource(show_spinner="Training the reputation model…")
def get_model() -> ReputationModel:
    if MODEL_PATH.exists():
        return ReputationModel.load(MODEL_PATH)
    return train_model(SimConfig())[0]


def build_config(p: dict) -> SimConfig:
    ticks = p["ticks"]
    cfg = SimConfig(
        ticks=ticks,
        capacity=p["capacity"],
        seed=p["seed"],
        crypto="fast",
    ).updated(
        honest={
            "n_agents": p["honest"],
            "n_humans": max(1, int(p["honest"] * 0.7)),
            "n_newcomers": p["newcomers"],
            "newcomer_window": (int(ticks * 0.3), int(ticks * 0.8)),
        },
        attack={
            "start": ticks // 5,
            "n_sybils": p["sybils"],
            "rate": float(p["rate"]),
            "ip_pool": p["ip_pool"],
            "budget": int(p["budget"] * 1_000_000),
            "whitewash": p["whitewash"],
        },
        atel={
            "price": int(round(p["price"] * 1_000_000)),
            "free_threshold": p["free_t"],
            "reject_threshold": p["reject_t"],
            "alpha": p["alpha"],
            "window": p["window"],
            "use_payment": p["use_payment"],
            "use_ml": p["use_ml"],
            "use_rep_scheduling": p["use_order"],
        },
    )
    if p["scenario"] == "Reputation farming":
        cfg = farming_config(cfg, strike=ticks // 2)
    elif p["scenario"] == "Credential abuse":
        cfg = violations_config(cfg)
    return cfg


@st.cache_data(show_spinner="Simulating all three defenses…", max_entries=32)
def run_all(params: dict) -> dict:
    cfg = build_config(params)
    model = get_model()
    out = {"start": cfg.attack.start, "ticks": cfg.ticks, "budget": cfg.attack.budget / 1e6,
           "free_t": cfg.atel.free_threshold, "reject_t": cfg.atel.reject_threshold}
    for kind in SYSTEMS:
        r = simulate(cfg, kind, model)
        out[kind] = {"summary": r.summary, "series": r.series, "traces": r.traces, "reasons": r.reasons}
    return out


# --- charts -----------------------------------------------------------------------------
def _smooth(values: np.ndarray, k: int = SMOOTH) -> np.ndarray:
    s = pd.Series(values, dtype=float)
    return s.rolling(k, min_periods=1).mean().to_numpy()


def _style(chart, height: int = 280):
    return (
        chart.properties(height=height)
        .configure(font="system-ui, -apple-system, 'Segoe UI', sans-serif", background=SURFACE)
        .configure_view(strokeWidth=0)
        .configure_axis(
            gridColor=GRID, domainColor=AXIS, tickColor=AXIS, tickSize=0, labelColor=INK2, titleColor=INK2,
            titleFontWeight="normal", labelFontSize=11, titleFontSize=11, labelPadding=6,
        )
        .configure_axisX(grid=False)
        .configure_legend(orient="top", labelColor=INK2, labelFontSize=12, symbolStrokeWidth=3, title=None)
        .configure_title(anchor="start", color=INK, fontSize=13, fontWeight="bold")
    )


def _event_rule(tick: int, label: str):
    data = pd.DataFrame({"tick": [tick], "label": [label]})
    rule = alt.Chart(data).mark_rule(color=INK2, strokeDash=[6, 4], strokeWidth=1.5).encode(x="tick:Q")
    text = alt.Chart(data).mark_text(align="left", dx=5, dy=-10, color=INK2, fontSize=11).encode(
        x="tick:Q", y=alt.value("height"), text="label:N"
    )
    return rule + text


def multi_line(df: pd.DataFrame, *, y_title: str, fmt: str, y_domain=None, event=None):
    """Lines per system with a crosshair that lists every system's value at the hovered tick."""
    names = list(SYSTEMS.values())
    color = alt.Color("series:N", scale=alt.Scale(domain=names, range=SYSTEM_COLORS))
    y_scale = alt.Scale(domain=y_domain) if y_domain else alt.Scale()
    base = alt.Chart(df).encode(x=alt.X("tick:Q", title="Time (ticks)"))
    lines = base.mark_line(strokeWidth=2).encode(
        y=alt.Y("value:Q", title=y_title, axis=alt.Axis(format=fmt), scale=y_scale), color=color
    )
    nearest = alt.selection_point(nearest=True, on="pointermove", fields=["tick"], empty=False)
    points = lines.mark_point(filled=True, size=60, stroke=SURFACE, strokeWidth=2).encode(
        opacity=alt.condition(nearest, alt.value(1), alt.value(0))
    )
    crosshair = (
        base.transform_pivot("series", value="value", groupby=["tick"])
        .mark_rule(color=INK2, strokeWidth=1)
        .encode(
            opacity=alt.condition(nearest, alt.value(0.5), alt.value(0)),
            tooltip=[alt.Tooltip("tick:Q", title="Tick")]
            + [alt.Tooltip(field=n, type="quantitative", title=n, format=fmt) for n in names],
        )
        .add_params(nearest)
    )
    layers = [lines, points, crosshair]
    if event is not None:
        layers.append(_event_rule(*event))
    return alt.layer(*layers)


def goodput_frame(data: dict) -> pd.DataFrame:
    frames = []
    for kind, name in SYSTEMS.items():
        series = data[kind]["series"]
        offered = series["offered"][:2].sum(axis=0)
        served = series["served"][:2].sum(axis=0)
        g = np.where(offered > 0, served / np.maximum(offered, 1), 1.0)
        frames.append(pd.DataFrame({"tick": np.arange(len(g)), "series": name, "value": _smooth(g)}))
    return pd.concat(frames)


def attack_frame(data: dict) -> pd.DataFrame:
    frames = []
    for kind, name in SYSTEMS.items():
        served = data[kind]["series"]["served"][2].astype(float)
        frames.append(pd.DataFrame({"tick": np.arange(len(served)), "series": name, "value": _smooth(served)}))
    return pd.concat(frames)


def tier_chart(data: dict, cls: int, title: str):
    traffic = data["atel"]["series"]["tier_traffic"][cls]  # slots: reject, paid, free, unauthenticated
    slot_of = {"FREE": 2, "PAID": 1, "REJECT": 0, "Invalid credentials": 3}
    rows = []
    for order, tier in enumerate(TIERS):
        counts = _smooth(traffic[slot_of[tier]].astype(float))
        rows.append(pd.DataFrame({"tick": np.arange(len(counts)), "tier": tier, "order": order, "count": counts}))
    df = pd.concat(rows)
    df = df[df.groupby("tier")["count"].transform("sum") > 0]
    area = alt.Chart(df).mark_area(stroke=SURFACE, strokeWidth=1).encode(
        x=alt.X("tick:Q", title="Time (ticks)"),
        y=alt.Y("count:Q", stack="zero", title="Requests per tick"),
        color=alt.Color("tier:N", scale=alt.Scale(domain=TIERS, range=TIER_COLORS), sort=TIERS),
        order=alt.Order("order:Q"),
        tooltip=[alt.Tooltip("tick:Q", title="Tick"), alt.Tooltip("tier:N", title="Tier"),
                 alt.Tooltip("count:Q", title="Requests/tick", format=".1f")],
    )
    return alt.layer(area, _event_rule(data["start"], "Attack")).properties(title=title)


def reputation_chart(data: dict):
    label = {"honest": CLASSES[0], "newcomer": CLASSES[1], "attacker": CLASSES[2]}
    rows = []
    for key, tr in data["atel"]["traces"].items():
        rows.append(pd.DataFrame({"agent": key, "class": label[tr["kind"]], "tick": tr["ticks"],
                                  "score": tr["scores"]}))
    if not rows:
        return None
    df = pd.concat(rows)
    lines = alt.Chart(df).mark_line(strokeWidth=2).encode(
        x=alt.X("tick:Q", title="Time (ticks)"),
        y=alt.Y("score:Q", title="Reputation score", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("class:N", scale=alt.Scale(domain=CLASSES, range=CLASS_COLORS)),
        detail="agent:N",
        tooltip=[alt.Tooltip("class:N", title="Agent"), alt.Tooltip("tick:Q", title="Tick"),
                 alt.Tooltip("score:Q", title="Score", format=".2f")],
    )
    th = pd.DataFrame({"score": [data["free_t"], data["reject_t"]],
                       "label": [f"FREE ≥ {data['free_t']:.2f}", f"REJECT < {data['reject_t']:.2f}"]})
    rules = alt.Chart(th).mark_rule(color=INK2, strokeDash=[6, 4], strokeWidth=1.5).encode(y="score:Q")
    above = alt.Chart(th.iloc[[0]]).mark_text(align="right", dy=-9, color=INK2, fontSize=11).encode(
        y="score:Q", x=alt.value("width"), text="label:N"
    )
    below = alt.Chart(th.iloc[[1]]).mark_text(align="right", dy=11, color=INK2, fontSize=11).encode(
        y="score:Q", x=alt.value("width"), text="label:N"
    )
    return alt.layer(rules, lines, above, below)


def spend_chart(data: dict):
    charged = data["atel"]["series"]["charged"][2]
    df = pd.DataFrame({"tick": np.arange(len(charged)), "spend": np.cumsum(charged) / 1e6})
    line = alt.Chart(df).mark_line(strokeWidth=2, color=SYSTEM_COLORS[0]).encode(
        x=alt.X("tick:Q", title="Time (ticks)"),
        y=alt.Y("spend:Q", title="Attacker spend (cumulative)", axis=alt.Axis(format="$,.2f")),
        tooltip=[alt.Tooltip("tick:Q", title="Tick"), alt.Tooltip("spend:Q", title="Spent", format="$,.3f")],
    )
    budget = pd.DataFrame({"spend": [data["budget"]], "label": [f"Budget ${data['budget']:,.2f}"]})
    rule = alt.Chart(budget).mark_rule(color=INK2, strokeDash=[6, 4], strokeWidth=1.5).encode(y="spend:Q")
    text = alt.Chart(budget).mark_text(align="left", dx=4, dy=-8, color=INK2, fontSize=11).encode(
        y="spend:Q", x=alt.value(0), text="label:N"
    )
    return alt.layer(line, rule, text)


# --- page ---------------------------------------------------------------------------------
def sidebar() -> dict:
    with st.sidebar:
        st.header("Scenario")
        scenario = st.radio(
            "Attack", SCENARIOS,
            help="Sybil flood: fresh identities flood from many IPs. Farming: sleepers earn the FREE tier, then "
                 "strike. Credential abuse: 30% of attack messages carry forged or invalid credentials.",
        )
        st.subheader("Network")
        capacity = st.slider("Service capacity (requests/tick)", 50, 200, 100, 10)
        honest = st.slider("Established honest agents", 20, 100, 50, 5)
        newcomers = st.slider("Newcomers joining during the attack", 0, 30, 10)
        st.subheader("Attacker")
        sybils = st.slider("Concurrent Sybil identities", 5, 60, 25)
        rate = st.slider("Requests per identity per tick", 2, 30, 12)
        ip_pool = st.select_slider("IP addresses it rotates through", [1, 5, 10, 25, 50, 100, 1000, 5000, 10000],
                                   value=5000, format_func=lambda v: f"{v:,}")
        budget = st.select_slider("Budget", [0, 1, 2, 5, 10, 20, 50], value=5, format_func=lambda v: f"${v}")
        whitewash = st.toggle("Replace rejected identities (whitewashing)", value=True)
        st.subheader("ATEL")
        price = st.select_slider("Price per paid message", [0.0001, 0.0005, 0.001, 0.002, 0.005, 0.01], value=0.001,
                                 format_func=lambda v: f"${v:g}")
        free_t = st.slider("FREE threshold", 0.55, 0.95, 0.75, 0.05)
        reject_t = st.slider("REJECT threshold", 0.05, 0.45, 0.35, 0.05)
        alpha = st.slider("Reputation EMA weight α", 0.1, 0.9, 0.3, 0.1)
        window = st.slider("Reputation window (ticks)", 2, 20, 5)
        use_payment = st.toggle("Micropayments for the PAID tier", value=True)
        use_ml = st.toggle("ML reputation updates", value=True)
        use_order = st.toggle("Serve by reputation under overload", value=True)
        st.subheader("Run")
        ticks = st.slider("Duration (ticks)", 150, 400, 300, 50)
        seed = int(st.number_input("Seed", 0, 10_000, 7))
    return dict(
        scenario=scenario, capacity=capacity, honest=honest, newcomers=newcomers, sybils=sybils, rate=rate,
        ip_pool=ip_pool, budget=budget, whitewash=whitewash, price=price, free_t=free_t, reject_t=reject_t,
        alpha=alpha, window=window, use_payment=use_payment, use_ml=use_ml, use_order=use_order, ticks=ticks,
        seed=seed,
    )


def summary_table(data: dict) -> pd.DataFrame:
    def pct(v):
        return "–" if v is None or v != v else f"{v:.1%}"

    rows = [
        ("Honest requests served under attack", "goodput_honest", pct),
        ("· established agents", "goodput_established", pct),
        ("· newcomers", "goodput_newcomer", pct),
        ("Attack requests reaching the service", "attack_reach", pct),
        ("Attack requests stopped at the edge", "attack_blocked", pct),
        ("Honest requests stopped at the edge", "honest_blocked", pct),
        ("Attacker spend", "attacker_spend_usd", lambda v: f"${v:,.2f}"),
        ("Sybil identities used", "identities_created", lambda v: f"{v:,}"),
        ("Mean time to reject a Sybil (ticks)", "time_to_ban_mean", lambda v: "–" if v != v else f"{v:.1f}"),
        ("Mean ATEL header per honest request", "header_bytes_honest", lambda v: "–" if v != v else f"{v:.0f} B"),
        ("Honest agents' spend", "honest_spend_usd", lambda v: f"${v:,.2f}"),
    ]
    table = {"Metric": [r[0] for r in rows]}
    for kind, name in SYSTEMS.items():
        s = data[kind]["summary"]
        table[name] = [fmt(s.get(key)) for _, key, fmt in rows]
    return pd.DataFrame(table)


def main() -> None:
    params = sidebar()
    st.title("ATEL: Agent Trust & Economy Layer")
    st.caption(
        "A MEC gateway between transport and application admits agent traffic by verifiable identity, a signed "
        "delegation chain, behavioural reputation and per-message micropayments. Every setting change re-runs "
        "the same scenario under no defense, per-IP rate limiting and ATEL, with identical honest traffic."
    )
    if params["reject_t"] >= 0.5 or params["free_t"] <= 0.5:
        st.error("New identities start at 0.50, so keep REJECT below 0.50 and FREE above it.")
        return
    data = run_all(params)
    atel, none = data["atel"]["summary"], data["none"]["summary"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Honest goodput under attack (ATEL)", f"{atel['goodput_honest']:.1%}",
              f"{100 * (atel['goodput_honest'] - none['goodput_honest']):+.1f} pts vs no defense", border=True)
    c2.metric("Attack requests reaching the service (ATEL)", f"{atel['attack_reach']:.1%}",
              f"{100 * (atel['attack_reach'] - none['attack_reach']):+.1f} pts vs no defense",
              delta_color="inverse", border=True)
    c3.metric("Attacker spend under ATEL", f"${atel['attacker_spend_usd']:,.2f}",
              f"of ${data['budget']:,.2f} budget", delta_color="off", border=True)
    ttb = atel["time_to_ban_mean"]
    c4.metric("Mean time to reject a Sybil", "–" if ttb != ttb else f"{ttb:.1f} ticks",
              f"{atel['identities_created']:,} identities used", delta_color="off", border=True)

    event = (data["start"], "Sleepers strike" if params["scenario"] == "Reputation farming" else "Attack starts")
    left, right = st.columns(2)
    with left:
        st.subheader("Honest requests served")
        st.altair_chart(
            _style(multi_line(goodput_frame(data), y_title="Share served (5-tick average)", fmt=".0%",
                              y_domain=[0, 1.02], event=event)),
            width="stretch", theme=None,
        )
    with right:
        st.subheader("Attack requests reaching the service")
        st.altair_chart(
            _style(multi_line(attack_frame(data), y_title="Requests per tick (5-tick average)", fmt=",.0f",
                              event=event)),
            width="stretch", theme=None,
        )

    st.subheader("How ATEL classified the traffic")
    left, right = st.columns(2)
    with left:
        st.altair_chart(_style(tier_chart(data, 0, "Established honest agents"), 240), width="stretch", theme=None)
    with right:
        st.altair_chart(_style(tier_chart(data, 2, "Attacker"), 240), width="stretch", theme=None)

    left, right = st.columns(2)
    with left:
        st.subheader("Reputation of sample agents")
        chart = reputation_chart(data)
        if chart is None:
            st.info("No reputation updates in this run.")
        else:
            st.altair_chart(_style(chart), width="stretch", theme=None)
    with right:
        st.subheader("What the attacker pays under ATEL")
        st.altair_chart(_style(spend_chart(data)), width="stretch", theme=None)

    st.subheader("All metrics")
    st.dataframe(summary_table(data), hide_index=True)
    if params["scenario"] == "Credential abuse":
        matrix = data["atel"]["reasons"].get("violations", {})
        st.subheader("Invalid credentials at the gateway")
        st.dataframe(
            pd.DataFrame(
                [{"Violation": k, "Outcome": o, "Messages": n} for k, outcomes in matrix.items() for o, n in
                 outcomes.items()]
            ),
            hide_index=True,
        )

    with st.expander("How the gateway decides"):
        st.markdown(
            "1. **Replay check**: the message's sequence number must exceed the agent's last authenticated one.\n"
            "2. **Delegation chain**: rooted at a human registered with the operator; every link narrows scope, "
            "budget and expiry; the target must be in scope. Verified once, then cached by hash.\n"
            "3. **Signatures**: the message (and, on first contact, every chain link).\n"
            "4. **Tier** from the reputation score: FREE passes at no cost, PAID must carry an x402-style "
            "payment (otherwise *402 Payment Required*), REJECT is dropped at the edge.\n"
            "5. **Under overload**, admitted requests are served in order of reputation; payments settle only "
            "for requests that were actually served.\n\n"
            "The score is an exponential moving average of `1 - p_malicious`, where `p_malicious` comes from a "
            "logistic regression on request rate, target diversity and failure rate."
        )


main()
