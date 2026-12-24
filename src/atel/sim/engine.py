"""The discrete-time simulation loop.

Each tick:
1. Agents emit requests (Poisson arrivals), which arrive in random interleaved order.
2. The defense admits, blocks or (ATEL) asks for payment. Under ATEL each request
   is signed as it reaches the gateway, a 402 is answered at once, and the agent
   learns its tier from the response.
3. Admitted requests are served in the defense's order, up to the service capacity.
   The rest are dropped. ATEL settles payments only for served requests.
4. Agents learn the outcome (their tier); the attacker whitewashes rejected identities.
5. Every reputation window ATEL rescores agents; every few ticks the ledger seals a block.
"""

from __future__ import annotations

import numpy as np

from ..gateway import GatewayConfig, MecGateway
from ..identity import OperatorRegistry, make_crypto
from ..ledger import Ledger
from ..reputation import ReputationModel, ReputationStore
from .agents import DROPPED, SERVED, AtelContext, Population
from .config import SimConfig
from .defenses import AtelDefense, Defense, IpRateLimit, NoDefense
from .metrics import Metrics, RunResult

DEFENSES = ("none", "iprl", "atel")
DEFENSE_NAMES = {"none": "No defense", "iprl": "IP rate limit", "atel": "ATEL"}


def make_defense(kind: str, cfg: SimConfig, crypto, registry, ledger, model, name: str | None = None) -> Defense:
    if kind == "none":
        return NoDefense()
    if kind == "iprl":
        return IpRateLimit(cfg.iprl.rate, cfg.iprl.burst)
    if kind == "atel":
        a = cfg.atel
        if a.use_ml and model is None:
            raise ValueError("ATEL with ML reputation needs a trained model (run `python -m atel.sim train`)")
        store = ReputationStore(
            init=a.init_score, alpha=a.alpha, free_threshold=a.free_threshold, reject_threshold=a.reject_threshold
        )
        gateway = MecGateway(
            crypto,
            registry,
            ledger,
            model,
            n_targets=cfg.n_targets,
            config=GatewayConfig(
                price=a.price, min_attempts=a.min_attempts, use_payment=a.use_payment, use_ml=a.use_ml
            ),
            store=store,
        )
        ctx = AtelContext(crypto, gateway.operator, a.price, a.use_payment)
        return AtelDefense(
            gateway,
            ctx,
            window=a.window,
            block_interval=a.block_interval,
            use_rep_scheduling=a.use_rep_scheduling,
            name=name or "ATEL",
        )
    raise ValueError(f"unknown defense: {kind!r}")


def simulate(
    cfg: SimConfig,
    defense: str | Defense = "atel",
    model: ReputationModel | None = None,
    *,
    name: str | None = None,
) -> RunResult:
    crypto = make_crypto(cfg.crypto)
    registry = OperatorRegistry()
    ledger = Ledger()
    population = Population(cfg, crypto, registry, ledger)
    if isinstance(defense, Defense):
        policy = defense
    else:
        policy = make_defense(defense, cfg, crypto, registry, ledger, model, name)
    gateway = None
    if policy.uses_atel:
        population.ctx = policy.ctx
        gateway = policy.gateway
    metrics = Metrics(cfg, population, gateway)
    rng = np.random.default_rng([cfg.seed, 2])  # arrival interleaving and service order
    capacity = cfg.capacity

    for t in range(cfg.ticks):
        reqs = population.generate(t)
        if len(reqs) > 1:
            reqs = [reqs[i] for i in rng.permutation(len(reqs))]
        if policy.uses_atel:
            population.forge_invalid(reqs)
        admitted = policy.admit(reqs, t)
        queue = policy.order(admitted, rng) if len(admitted) > capacity else admitted
        for r in queue[:capacity]:
            r.status = SERVED
            policy.on_served(r, t)
        for r in queue[capacity:]:
            r.status = DROPPED
            policy.on_dropped(r, t)
        population.feedback(reqs)
        changes = policy.end_tick(t)
        population.end_tick(t)
        metrics.record(t, reqs, changes)

    return metrics.result(name or policy.name, ledger)


def compare(cfg: SimConfig, model: ReputationModel | None, defenses=DEFENSES) -> dict[str, RunResult]:
    """Run the same scenario (same seed, same honest traffic) under each defense."""
    return {kind: simulate(cfg, kind, model) for kind in defenses}
