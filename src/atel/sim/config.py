"""Simulation parameters and scenario presets.

Time is in ticks (1 tick ~ 1 second) and money in micro-dollars (1 USD = 1_000_000).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class HonestConfig:
    n_agents: int = 50  # established agents, active from t = 0
    n_humans: int = 35  # registered subscribers owning them
    power_share: float = 0.2  # share of heavy (but honest) agents
    casual_rate: tuple[float, float] = (0.3, 1.0)  # requests per tick, uniform range
    power_rate: tuple[float, float] = (1.5, 3.0)
    casual_favorites: tuple[int, int] = (1, 3)  # number of targets an agent talks to
    power_favorites: tuple[int, int] = (2, 4)
    fail_prob: tuple[float, float] = (0.02, 0.08)  # application-level failures
    sub_agent_share: float = 0.3  # agents acting through a sub-agent (2-link chain)
    n_public_ips: int = 8  # carrier-grade NAT: many subscribers share few public IPs
    n_newcomers: int = 10  # honest agents that join while the attack is running
    newcomer_window: tuple[int, int] = (90, 240)
    wallet: int = 5_000_000  # per human ($5)
    agent_budget: int = 2_000_000  # delegation budget per agent ($2; sub-agents get half)


@dataclass(frozen=True)
class AttackConfig:
    enabled: bool = True
    start: int = 60  # flood start, or the strike tick when farming
    n_humans: int = 3  # registered accounts the attacker controls
    n_sybils: int = 25  # identities active at the same time
    rate: float = 12.0  # requests per tick per identity
    fail_prob: float = 0.6  # most attack requests are junk (scraping, credential stuffing)
    spread: float = 0.0  # per-identity jitter of rate and fail_prob (used for training data)
    stealthy_share: float = 0.0  # share of identities using a low-and-slow profile
    ip_pool: int = 5000  # addresses to rotate through (botnet, proxies, IPv6)
    ip_cost: int = 0  # micro-dollars per distinct address used
    budget: int = 5_000_000  # attacker money across its wallets ($5)
    whitewash: bool = True  # replace an identity as soon as it is rejected
    farming: bool = False  # sleepers earn reputation from t = 0, then strike at `start`
    invalid_share: float = 0.0  # share of attack messages carrying invalid credentials


@dataclass(frozen=True)
class AtelConfig:
    price: int = 1000  # per message in the PAID tier ($0.001)
    init_score: float = 0.5
    alpha: float = 0.3
    free_threshold: float = 0.75
    reject_threshold: float = 0.35
    window: int = 5  # ticks per reputation window
    min_attempts: int = 3
    use_payment: bool = True
    use_ml: bool = True
    use_rep_scheduling: bool = True
    block_interval: int = 10  # ticks per ledger block


@dataclass(frozen=True)
class IpRateLimitConfig:
    # Token bucket per public IP. Set just above the heaviest honest NAT address so
    # that, without an attack, honest collateral damage stays small.
    rate: float = 12.0
    burst: float = 24.0


@dataclass(frozen=True)
class SimConfig:
    ticks: int = 300
    n_targets: int = 20  # service endpoints behind the gateway
    capacity: int = 100  # requests the services can serve per tick, in total
    payload_bytes: int = 1024  # nominal application payload, for overhead ratios
    seed: int = 7
    crypto: str = "fast"  # "ed25519" or "fast"
    honest: HonestConfig = field(default_factory=HonestConfig)
    attack: AttackConfig = field(default_factory=AttackConfig)
    atel: AtelConfig = field(default_factory=AtelConfig)
    iprl: IpRateLimitConfig = field(default_factory=IpRateLimitConfig)

    def updated(self, **changes) -> "SimConfig":
        """Copy with changes; sections take dicts, e.g. ``cfg.updated(ticks=100, attack={"budget": 0})``."""
        top = {}
        for key, value in changes.items():
            if isinstance(value, dict):
                top[key] = replace(getattr(self, key), **value)
            else:
                top[key] = value
        return replace(self, **top)


def farming_config(cfg: SimConfig, strike: int = 150) -> SimConfig:
    """Sleeper Sybils behave honestly from t = 0, earn the FREE tier, then flood at ``strike``."""
    return cfg.updated(attack={"farming": True, "start": strike})


def violations_config(cfg: SimConfig, share: float = 0.3) -> SimConfig:
    """A share of attack messages carry forged, replayed or out-of-policy credentials."""
    return cfg.updated(attack={"invalid_share": share})


def calibration_config(cfg: SimConfig) -> SimConfig:
    """Labelled traffic for training the reputation model: honest agents plus flooding
    and low-and-slow attackers with jittered parameters, from t = 0 and without defense."""
    return cfg.updated(
        ticks=200,
        honest={"n_newcomers": 0},
        attack={"start": 0, "n_sybils": 40, "stealthy_share": 0.5, "spread": 0.5, "whitewash": False},
    )


def quick(cfg: SimConfig) -> SimConfig:
    """Half the duration, population and capacity: fast iteration with similar dynamics."""
    h, a = cfg.honest, cfg.attack
    return cfg.updated(
        ticks=cfg.ticks // 2,
        capacity=cfg.capacity // 2,
        honest={
            "n_agents": h.n_agents // 2,
            "n_humans": max(1, h.n_humans // 2),
            "n_public_ips": max(1, h.n_public_ips // 2),
            "n_newcomers": h.n_newcomers // 2,
            "newcomer_window": (h.newcomer_window[0] // 2, h.newcomer_window[1] // 2),
        },
        attack={"start": a.start // 2, "n_sybils": max(1, a.n_sybils // 2), "budget": a.budget // 4},
    )
