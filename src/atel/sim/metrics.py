"""Per-tick counters and the run summary.

Each summary covers the four metric families:
honest goodput, attacker cost, detection, and protocol overhead.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from ..ledger import MICRO, PAYMENT_SIZE
from ..reputation import Tier
from .agents import BLOCKED, CLASS_NAMES, DROPPED, SERVED, Cls, Population, Request
from .config import SimConfig

TIER_SLOTS = ("reject", "paid", "free", "unauthenticated")


@dataclass
class RunResult:
    name: str
    cfg: SimConfig
    series: dict[str, np.ndarray]
    summary: dict[str, float]
    reasons: dict[str, dict]  # class -> block reason -> count; "violations" -> kind -> outcome -> count
    traces: dict[str, dict] = field(default_factory=dict)  # sampled reputation trajectories (ATEL only)
    scores_end: dict[str, float] = field(default_factory=dict)  # honest agent (hex key) -> final score (ATEL only)
    extra: dict = field(default_factory=dict)  # scenario-specific details (hex keys of victims, demoted agents)

    def goodput_series(self, classes=(Cls.HONEST, Cls.NEWCOMER)) -> np.ndarray:
        idx = [int(c) for c in classes]
        offered = self.series["offered"][idx].sum(axis=0)
        served = self.series["served"][idx].sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(offered > 0, served / np.maximum(offered, 1), np.nan)


def _frac(num: float, den: float) -> float:
    return float(num) / float(den) if den else float("nan")


class Metrics:
    def __init__(self, cfg: SimConfig, population: Population, gateway=None) -> None:
        self.cfg = cfg
        self.population = population
        self.gateway = gateway  # MecGateway when ATEL is in use
        T = cfg.ticks
        shape = (3, T)
        self.offered = np.zeros(shape, np.int64)
        self.served = np.zeros(shape, np.int64)
        self.blocked = np.zeros(shape, np.int64)
        self.dropped = np.zeros(shape, np.int64)
        self.charged = np.zeros(shape, np.int64)
        self.header_bytes = np.zeros(shape, np.int64)
        self.header_msgs = np.zeros(shape, np.int64)
        self.challenges = np.zeros(shape, np.int64)
        self.tier_traffic = np.zeros((3, len(TIER_SLOTS), T), np.int64)
        self.reasons = [Counter() for _ in range(3)]
        self.violations: Counter[tuple[str, str]] = Counter()  # (violation kind, outcome)
        self.ban_tick: dict[bytes, int] = {}
        self.free_tick: dict[bytes, int] = {}
        self.demoted: set[bytes] = set()
        self.demote_ticks: dict[bytes, list[int]] = {}
        self.score_log: dict[bytes, list[tuple[int, float]]] = {}

    def record(self, t: int, reqs: list[Request], changes) -> None:
        for r in reqs:
            c = r.cls
            self.offered[c, t] += 1
            status = r.status
            if status == SERVED:
                self.served[c, t] += 1
                self.charged[c, t] += r.charged
            elif status == DROPPED:
                self.dropped[c, t] += 1
            elif status == BLOCKED:
                self.blocked[c, t] += 1
                self.reasons[c][r.reason] += 1
            if r.violation is not None:
                self.violations[(r.violation, r.reason if status == BLOCKED else "admitted")] += 1
            msg = r.msg
            if msg is not None:
                size = msg.wire_size()
                if r.challenged:  # the unpaid first attempt went over the wire too
                    self.challenges[c, t] += 1
                    self.header_msgs[c, t] += 1
                    size += size - PAYMENT_SIZE
                self.header_bytes[c, t] += size
                self.header_msgs[c, t] += 1
                d = r.decision
                slot = 3 if d is None or not d.authenticated or d.tier is None else int(d.tier)
                self.tier_traffic[c, slot, t] += 1

        for pk, old, new in changes:
            if new == Tier.REJECT:
                self.ban_tick.setdefault(pk, t)
            if new == Tier.FREE:
                self.free_tick.setdefault(pk, t)
            if old == Tier.FREE and new != Tier.FREE:
                self.demoted.add(pk)
                self.demote_ticks.setdefault(pk, []).append(t)

        gw = self.gateway
        if gw is not None and (t + 1) % self.cfg.atel.window == 0:
            score = gw.store.score
            for agent in self.population.by_pk.values():
                if agent.first_tick is not None and agent.active:
                    log = self.score_log.get(agent.pk)
                    if log is None:  # every identity starts at the initial score
                        log = self.score_log[agent.pk] = [(agent.first_tick, gw.store.init)]
                    log.append((t, score(agent.pk)))

    # ------------------------------------------------------------------------------
    def result(self, name: str, ledger) -> RunResult:
        cfg, pop = self.cfg, self.population
        T = cfg.ticks
        t0 = cfg.attack.start if cfg.attack.enabled else 0
        w = slice(t0, T)
        H, N, A = int(Cls.HONEST), int(Cls.NEWCOMER), int(Cls.ATTACKER)
        hn = [H, N]
        off, srv, blk = self.offered, self.served, self.blocked

        honest_off_t = off[hn, w].sum(axis=0)
        honest_srv_t = srv[hn, w].sum(axis=0)
        per_tick = np.where(honest_off_t > 0, honest_srv_t / np.maximum(honest_off_t, 1), 1.0)

        attackers = pop.attackers
        identities = [a for a in attackers if a.first_tick is not None and a.profile in ("flood", "stealthy", "sleeper")]
        bans = [self.ban_tick[a.pk] - a.first_tick for a in identities if a.pk in self.ban_tick]
        honest_agents = [a for a in pop.honest if a.first_tick is not None]
        established = [a for a in honest_agents if a.cls == Cls.HONEST]
        newcomers = [a for a in honest_agents if a.cls == Cls.NEWCOMER]
        to_free = [self.free_tick[a.pk] - a.join_tick for a in newcomers if a.pk in self.free_tick]

        ip_cost = cfg.attack.ip_cost * len(pop.attacker.ips_used)
        attacker_paid = int(self.charged[A].sum())
        attacker_spend = attacker_paid + ip_cost
        attack_served = int(srv[A, w].sum())
        hmsgs = self.header_msgs[hn].sum()
        amsgs = self.header_msgs[A].sum()

        s = {
            # 1. honest goodput
            "goodput_honest": _frac(srv[hn, w].sum(), off[hn, w].sum()),
            "goodput_established": _frac(srv[H, w].sum(), off[H, w].sum()),
            "goodput_newcomer": _frac(srv[N, w].sum(), off[N, w].sum()),
            "goodput_before_attack": _frac(srv[hn, :t0].sum(), off[hn, :t0].sum()),
            "ticks_below_90pct": int((per_tick < 0.9).sum()),
            # 2. attacker cost and effect
            "attack_offered": int(off[A, w].sum()),
            "attack_served": attack_served,
            "attack_reach": _frac(attack_served, off[A, w].sum()),
            "attacker_spend_usd": attacker_spend / MICRO,
            "attacker_payments_usd": attacker_paid / MICRO,
            "attacker_spend_before_attack_usd": int(self.charged[A, :t0].sum()) / MICRO,
            "attacker_ip_cost_usd": ip_cost / MICRO,
            "cost_per_delivered_usd": _frac(attacker_spend, attack_served) / MICRO if attack_served else float("nan"),
            "attacker_ips_used": len(pop.attacker.ips_used),
            "identities_created": len(identities),
            # 3. detection
            "attack_blocked": _frac(blk[A, w].sum(), off[A, w].sum()),
            "honest_blocked": _frac(blk[hn, w].sum(), off[hn, w].sum()),
            "identities_banned_pct": 100 * _frac(len(bans), len(identities)),
            "time_to_ban_mean": float(np.mean(bans)) if bans else float("nan"),
            "time_to_ban_median": float(np.median(bans)) if bans else float("nan"),
            "honest_ever_banned_pct": 100 * _frac(sum(a.pk in self.ban_tick for a in honest_agents), len(honest_agents)),
            "honest_demoted_pct": 100 * _frac(sum(a.pk in self.demoted for a in honest_agents), len(honest_agents)),
            "established_free_at_attack_pct": 100
            * _frac(sum(self.free_tick.get(a.pk, T) < t0 for a in established), len(established)),
            "newcomer_ticks_to_free": float(np.mean(to_free)) if to_free else float("nan"),
            # 4. overhead and honest cost
            "header_bytes_honest": _frac(self.header_bytes[hn].sum(), hmsgs),
            "header_bytes_attacker": _frac(self.header_bytes[A].sum(), amsgs),
            "header_overhead_pct": 100 * _frac(self.header_bytes[hn].sum(), hmsgs) / cfg.payload_bytes if hmsgs else 0.0,
            "challenges_per_1k_honest": 1000 * _frac(self.challenges[hn].sum(), hmsgs) if hmsgs else 0.0,
            "honest_spend_usd": int(self.charged[hn].sum()) / MICRO,
            "newcomer_spend_usd": _frac(self.charged[N].sum(), len(newcomers)) / MICRO if newcomers else 0.0,
            "ledger_blocks": len(ledger.blocks) - 1,
            "ledger_valid": bool(ledger.verify_chain()),
        }
        series = {
            "offered": self.offered,
            "served": self.served,
            "blocked": self.blocked,
            "dropped": self.dropped,
            "charged": self.charged,
            "challenges": self.challenges,
            "tier_traffic": self.tier_traffic,
        }
        if self.violations:
            s["violations_sent"] = int(sum(self.violations.values()))
            s["violations_blocked_pct"] = 100 * _frac(
                sum(n for (_, outcome), n in self.violations.items() if outcome != "admitted"), s["violations_sent"]
            )
            victims = pop.attacker.impersonated
            if self.gateway is not None and victims:
                tiers = [self.gateway.store.tier(pk) for pk in victims]
                s["impersonated_victims"] = len(victims)
                s["victims_still_free_pct"] = 100 * _frac(sum(t == Tier.FREE for t in tiers), len(tiers))
                s["victims_ever_demoted"] = int(sum(pk in self.demoted for pk in victims))
        if cfg.attack.farming and self.gateway is not None:
            strike = cfg.attack.start
            sleepers = [a for a in attackers if a.profile == "sleeper"]
            free_at_strike = [a for a in sleepers if self.free_tick.get(a.pk, T) < strike]
            demotions = [
                min(x for x in self.demote_ticks[a.pk] if x >= strike) - strike
                for a in free_at_strike
                if any(x >= strike for x in self.demote_ticks.get(a.pk, []))
            ]
            bans = [self.ban_tick[a.pk] - strike for a in sleepers if self.ban_tick.get(a.pk, -1) >= strike]
            s["sleepers_free_at_strike_pct"] = 100 * _frac(len(free_at_strike), len(sleepers))
            s["sleeper_demotion_delay"] = float(np.mean(demotions)) if demotions else float("nan")
            s["sleeper_ban_delay"] = float(np.mean(bans)) if bans else float("nan")
            s["farming_cost_usd"] = s["attacker_spend_before_attack_usd"]

        reasons: dict[str, dict] = {CLASS_NAMES[c]: dict(self.reasons[c]) for c in range(3)}
        if self.violations:
            matrix: dict[str, dict[str, int]] = {}
            for (kind, outcome), n in sorted(self.violations.items()):
                matrix.setdefault(kind, {})[outcome] = n
            reasons["violations"] = matrix
        scores_end, extra = {}, {}
        if self.gateway is not None:
            scores_end = {a.pk.hex(): self.gateway.store.score(a.pk) for a in honest_agents}
            extra["demoted"] = sorted(a.pk.hex() for a in honest_agents if a.pk in self.demoted)
            extra["impersonated"] = sorted(pk.hex() for pk in pop.attacker.impersonated)
        return RunResult(name, cfg, series, s, reasons, self._traces(), scores_end, extra)

    def _traces(self) -> dict[str, dict]:
        """A few representative reputation trajectories for plotting."""
        if not self.score_log:
            return {}
        pop = self.population
        picks: list[tuple[str, object]] = []
        established = [a for a in pop.honest if a.cls == Cls.HONEST and a.pk in self.score_log]
        for profile in ("casual", "power"):
            picks += [("honest", a) for a in established if a.profile == profile][:2]
        picks += [("newcomer", a) for a in pop.honest if a.cls == Cls.NEWCOMER and a.pk in self.score_log][:3]
        attackers = [a for a in pop.attackers if a.pk in self.score_log and a.profile in ("flood", "stealthy", "sleeper")]
        first_wave = [a for a in attackers if a.join_tick == min(x.join_tick for x in attackers)] if attackers else []
        picks += [("attacker", a) for a in first_wave[:3]]
        picks += [("attacker", a) for a in attackers if a not in first_wave][:3]
        traces = {}
        for kind, agent in picks:
            log = self.score_log[agent.pk]
            key = f"{kind}:{agent.pk[:3].hex()}"
            traces[key] = {
                "kind": kind,
                "profile": agent.profile,
                "ticks": [p[0] for p in log],
                "scores": [p[1] for p in log],
                "banned_at": self.ban_tick.get(agent.pk),
            }
        return traces
