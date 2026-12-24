"""Simulated agents: honest users, newcomers and a Sybil attacker.

Every agent owns an identity (a key pair) and a delegation chain rooted at a
registered human. Each tick it emits requests according to a ``Behavior``. When
ATEL is in use, requests are wrapped into signed ATEL messages.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from ..delegation import Chain, chain_hash, scope_mask, sign_link
from ..gateway import Decision, Reason
from ..identity import CryptoProvider, KeyPair, OperatorRegistry
from ..ledger import Ledger, sign_payment
from ..message import AtelMessage, payload_digest
from ..reputation import Tier
from .config import SimConfig


class Cls(IntEnum):
    HONEST = 0  # established honest agents, active from the start
    NEWCOMER = 1  # honest agents that join while the attack is running
    ATTACKER = 2


CLASS_NAMES = ("honest", "newcomer", "attacker")

# Request status
PENDING, SERVED, DROPPED, BLOCKED = range(4)

ATTACK_IP_BASE = 1_000_000  # attacker addresses never collide with the honest NAT pool

# Low-and-slow attacker profile (used in the calibration data and optionally in scenarios).
STEALTHY_RATE = (2.0, 5.0)
STEALTHY_TARGETS = (6, 12)
STEALTHY_FAIL = (0.15, 0.35)

VIOLATIONS = ("impersonation", "replay", "forged_chain", "expired", "scope_escalation", "unregistered_root")


@dataclass(slots=True)
class Behavior:
    rate: float  # Poisson mean of requests per tick
    targets: np.ndarray | None  # targets the agent uses; None means uniform over all
    fail_prob: float  # probability that a request fails at the application


@dataclass(slots=True, eq=False)
class Request:
    sender: "Agent"
    cls: int
    ip: int
    target: int
    valid: bool
    tick: int
    msg: AtelMessage | None = None
    status: int = PENDING
    reason: str | None = None
    decision: Decision | None = None
    charged: int = 0  # micro-dollars paid for this request
    challenged: bool = False  # received a 402 and retried with a payment
    violation: str | None = None  # simulation label for invalid-credential messages


@dataclass(slots=True)
class AtelContext:
    """What agents need to build ATEL messages."""

    crypto: CryptoProvider
    payee: bytes
    price: int
    use_payment: bool


@dataclass(slots=True)
class Human:
    keys: KeyPair
    name: str


class Agent:
    """One agent identity: keys, delegation chain and behaviour."""

    def __init__(
        self,
        cls: Cls,
        keys: KeyPair,
        chain: Chain,
        behavior: Behavior,
        *,
        rng: np.random.Generator,
        ip: int,
        ip_pool: int = 0,
        join_tick: int = 0,
        strike: int | None = None,
        strike_behavior: Behavior | None = None,
        profile: str = "",
    ) -> None:
        self.cls = cls
        self.keys = keys
        self.pk = keys.public
        self.chain = chain
        self.chain_ref = chain_hash(chain)
        self.root = chain[0].issuer
        self.behavior = behavior
        self.rng = rng
        self.ip = ip
        self.ip_pool = ip_pool
        self.join_tick = join_tick
        self.strike = strike
        self.strike_behavior = strike_behavior
        self.profile = profile
        self.active = True
        self.seq = 0
        self.nonce = 0
        self.chain_cached = False
        self.known_tier: Tier | None = None
        self.first_tick: int | None = None

    @property
    def malicious(self) -> bool:
        return self.cls == Cls.ATTACKER

    def behavior_at(self, t: int) -> Behavior:
        if self.strike is not None and t >= self.strike:
            return self.strike_behavior
        return self.behavior

    def requests(self, t: int, n_targets: int) -> list[Request]:
        b = self.behavior_at(t)
        n = int(self.rng.poisson(b.rate))
        if n == 0:
            return []
        if self.first_tick is None:
            self.first_tick = t
        rng = self.rng
        if b.targets is None:
            targets = rng.integers(0, n_targets, n)
        else:
            targets = b.targets[rng.integers(0, len(b.targets), n)]
        valid = rng.random(n) >= b.fail_prob
        if self.ip_pool:
            ips = (self.ip + rng.integers(0, self.ip_pool, n)).tolist()
        else:
            ips = [self.ip] * n
        cls = int(self.cls)
        return [Request(self, cls, ips[i], int(targets[i]), bool(valid[i]), t) for i in range(n)]

    # ATEL ------------------------------------------------------------------------
    def make_message(self, req: Request, ctx: AtelContext, *, pay: bool, price: int | None = None) -> AtelMessage:
        self.seq += 1
        msg = AtelMessage(self.pk, self.seq, req.tick, req.target, payload_digest(self.pk, self.seq, req.target))
        if self.chain_cached:
            msg.chain_ref = self.chain_ref
        else:  # first contact: the full chain, afterwards only its 32-byte reference
            msg.chain = self.chain
        if pay:
            self.nonce += 1
            msg.payment = sign_payment(ctx.crypto, self.keys, ctx.payee, price or ctx.price, self.nonce)
        msg.signature = ctx.crypto.sign(self.keys, msg.signing_bytes())
        return msg

    def wrap(self, req: Request, ctx: AtelContext) -> None:
        """Attach payment up front when the agent knows it is in the PAID tier (avoids a 402)."""
        req.msg = self.make_message(req, ctx, pay=ctx.use_payment and self.known_tier is Tier.PAID)

    def answer_402(self, req: Request, ctx: AtelContext, price: int) -> AtelMessage:
        """x402 retry: the same request, now carrying a payment authorization."""
        return self.make_message(req, ctx, pay=True, price=price)

    def on_decision(self, decision: Decision) -> None:
        if decision.authenticated:
            self.chain_cached = True
        if decision.tier is not None:
            self.known_tier = decision.tier


def _new_keys(crypto: CryptoProvider, rng: np.random.Generator) -> KeyPair:
    return crypto.keypair_from_seed(rng.bytes(32))


def _uniform(rng: np.random.Generator, bounds: tuple[float, float]) -> float:
    return float(rng.uniform(bounds[0], bounds[1]))


class Attacker:
    """Controls a set of Sybil identities under a few registered human accounts."""

    def __init__(
        self,
        cfg: SimConfig,
        crypto: CryptoProvider,
        registry: OperatorRegistry,
        ledger: Ledger,
        rng: np.random.Generator,
        on_spawn,
    ) -> None:
        self.cfg = cfg
        self.a = cfg.attack
        self.crypto = crypto
        self.registry = registry
        self.ledger = ledger
        self.rng = rng
        self.on_spawn = on_spawn
        self.humans: list[Human] = []
        if self.a.enabled:
            for i in range(self.a.n_humans):
                human = Human(_new_keys(crypto, rng), f"attacker-{i}")
                registry.register(human.keys.public, human.name)
                share = self.a.budget // self.a.n_humans + (self.a.budget % self.a.n_humans if i == 0 else 0)
                ledger.mint(human.keys.public, share)
                self.humans.append(human)
        self.identities: list[Agent] = []
        self.created = 0
        self.ips_used: set[int] = set()
        self._flagged: list[Agent] = []
        # invalid-credential attacks
        self.victims: list[Agent] = []
        self.impersonated: set[bytes] = set()
        self.honest_humans: list[Human] = []
        self._captured: list[AtelMessage] = []
        self._forgers: dict[str, Agent] = {}
        self._fake_seq = 10**12

    # identities ------------------------------------------------------------------
    def _flood_behavior(self) -> Behavior:
        a, rng = self.a, self.rng
        if a.stealthy_share and rng.random() < a.stealthy_share:
            k = int(rng.integers(STEALTHY_TARGETS[0], STEALTHY_TARGETS[1] + 1))
            return Behavior(
                _uniform(rng, STEALTHY_RATE),
                rng.choice(self.cfg.n_targets, k, replace=False),
                _uniform(rng, STEALTHY_FAIL),
            )
        jitter = (1 - a.spread, 1 + a.spread)
        rate = a.rate * _uniform(rng, jitter) if a.spread else a.rate
        fail = min(0.95, a.fail_prob * _uniform(rng, jitter)) if a.spread else a.fail_prob
        return Behavior(rate, None, fail)

    def _sleeper_behavior(self) -> Behavior:
        h, rng = self.cfg.honest, self.rng
        k = int(rng.integers(h.casual_favorites[0], h.casual_favorites[1] + 1))
        return Behavior(
            _uniform(rng, h.casual_rate),
            rng.choice(self.cfg.n_targets, k, replace=False),
            _uniform(rng, h.fail_prob),
        )

    def _spawn(self, t: int, *, sleeper: bool) -> Agent:
        keys = _new_keys(self.crypto, self.rng)
        # Spread identities over the attacker's accounts that still have money.
        funded = [hm for hm in self.humans if self.ledger.available(hm.keys.public) > 0] or self.humans
        human = funded[self.created % len(funded)]
        link = sign_link(
            self.crypto,
            human.keys,
            keys.public,
            scope=scope_mask(range(self.cfg.n_targets)),
            budget=max(1, self.a.budget),
            expiry=self.cfg.ticks + 1000,
        )
        if sleeper:
            agent = Agent(
                Cls.ATTACKER,
                keys,
                (link,),
                self._sleeper_behavior(),
                rng=self.rng,
                ip=ATTACK_IP_BASE,
                ip_pool=self.a.ip_pool,
                join_tick=t,
                strike=self.a.start,
                strike_behavior=self._flood_behavior(),
                profile="sleeper",
            )
        else:
            behavior = self._flood_behavior()
            profile = "flood" if behavior.targets is None else "stealthy"
            agent = Agent(
                Cls.ATTACKER,
                keys,
                (link,),
                behavior,
                rng=self.rng,
                ip=ATTACK_IP_BASE,
                ip_pool=self.a.ip_pool,
                join_tick=t,
                profile=profile,
            )
        self.identities.append(agent)
        self.created += 1
        self.on_spawn(agent)
        return agent

    def generate(self, t: int) -> list[Request]:
        a = self.a
        if not a.enabled:
            return []
        if a.farming and t == 0:
            for _ in range(a.n_sybils):
                self._spawn(0, sleeper=True)
        elif not a.farming and t == a.start:
            for _ in range(a.n_sybils):
                self._spawn(t, sleeper=False)
        reqs: list[Request] = []
        n_targets = self.cfg.n_targets
        for agent in self.identities:
            reqs.extend(agent.requests(t, n_targets))
        for r in reqs:
            self.ips_used.add(r.ip)
        return reqs

    def observe(self, req: Request) -> None:
        """Whitewashing trigger: an identity that got rejected is abandoned."""
        agent = req.sender
        if self.a.whitewash and req.decision.reason == Reason.LOW_REPUTATION.value and agent.active:
            agent.active = False
            self._flagged.append(agent)

    def end_tick(self, t: int) -> None:
        """Whitewashing: drop rejected identities and create fresh ones (identities are free)."""
        for agent in self._flagged:
            self.identities.remove(agent)
            self._spawn(t + 1, sleeper=agent.profile == "sleeper" and t + 1 < self.a.start)
        self._flagged.clear()

    # invalid credentials -----------------------------------------------------------
    def capture(self, msgs: list[AtelMessage]) -> None:
        """Sniffed honest traffic, kept for replay attempts."""
        self._captured.extend(msgs)
        del self._captured[:-200]

    def _forger(self, kind: str) -> Agent:
        """A throwaway identity whose credentials violate policy in a specific way."""
        if kind in self._forgers:
            return self._forgers[kind]
        crypto, rng, n = self.crypto, self.rng, self.cfg.n_targets
        keys = _new_keys(crypto, rng)
        everything = scope_mask(range(n))
        human = self.humans[0].keys
        far = self.cfg.ticks + 1000
        if kind == "forged_chain":  # claims a registered honest human as root, without their key
            victim_root = self.honest_humans[0].keys.public
            fake = sign_link(crypto, _new_keys(crypto, rng), keys.public, scope=everything, budget=10**9, expiry=far)
            chain = (type(fake)(victim_root, fake.subject, fake.scope, fake.budget, fake.expiry, fake.signature),)
        elif kind == "expired":
            chain = (sign_link(crypto, human, keys.public, scope=everything, budget=10**6, expiry=0),)
        elif kind == "scope_escalation":
            mid = _new_keys(crypto, rng)
            parent = sign_link(crypto, human, mid.public, scope=scope_mask([0]), budget=10**6, expiry=far)
            child = sign_link(crypto, mid, keys.public, scope=everything, budget=10**6, expiry=far)
            chain = (parent, child)
        elif kind == "unregistered_root":
            stranger = _new_keys(crypto, rng)  # a self-made "human", never registered
            chain = (sign_link(crypto, stranger, keys.public, scope=everything, budget=10**9, expiry=far),)
        else:
            raise ValueError(kind)
        forger = Agent(Cls.ATTACKER, keys, chain, Behavior(0.0, None, 1.0), rng=rng, ip=ATTACK_IP_BASE, profile=kind)
        self._forgers[kind] = forger
        return forger

    def forge(self, req: Request, ctx: AtelContext) -> None:
        """Replace an attack request's message with one carrying invalid credentials."""
        kind = VIOLATIONS[int(self.rng.integers(len(VIOLATIONS)))]
        if kind == "replay" and not self._captured:
            kind = "impersonation"
        victims = [v for v in self.victims if v.chain_cached] if kind == "impersonation" else []
        if kind == "impersonation" and not victims:
            kind = "forged_chain"
        req.violation = kind
        if kind == "replay":
            req.msg = self._captured[int(self.rng.integers(len(self._captured)))]
        elif kind == "impersonation":
            # Claims to be a trusted agent (its key and chain reference are public)
            # but cannot sign as it. A huge seq tries to lock the victim out.
            victim = victims[int(self.rng.integers(len(victims)))]
            self.impersonated.add(victim.pk)
            target = int(victim.behavior.targets[0]) if victim.behavior.targets is not None else 0
            self._fake_seq += 1
            msg = AtelMessage(
                victim.pk,
                self._fake_seq,
                req.tick,
                target,
                payload_digest(victim.pk, self._fake_seq, target),
                chain_ref=victim.chain_ref,
            )
            msg.signature = self.rng.bytes(64)
            req.msg = msg
        else:
            forger = self._forger(kind)
            req.msg = forger.make_message(req, ctx, pay=False)


class Population:
    """All agents of one run. Same seed, same honest agents and arrivals, for every defense."""

    def __init__(self, cfg: SimConfig, crypto: CryptoProvider, registry: OperatorRegistry, ledger: Ledger) -> None:
        self.cfg = cfg
        self.crypto = crypto
        setup_seq, honest_seq, attack_seq, misc_seq = np.random.SeedSequence(cfg.seed).spawn(4)
        rng = np.random.default_rng(setup_seq)
        self.misc_rng = np.random.default_rng(misc_seq)
        self.by_pk: dict[bytes, Agent] = {}
        self.ctx: AtelContext | None = None

        h = cfg.honest
        self.humans = [Human(_new_keys(crypto, rng), f"subscriber-{i}") for i in range(h.n_humans)]
        for human in self.humans:
            registry.register(human.keys.public, human.name)
            ledger.mint(human.keys.public, h.wallet)

        n_total = h.n_agents + h.n_newcomers
        agent_rngs = [np.random.default_rng(s) for s in honest_seq.spawn(n_total)]
        expiry = cfg.ticks + 1000
        everything = scope_mask(range(cfg.n_targets))
        self.honest: list[Agent] = []
        for i in range(n_total):
            newcomer = i >= h.n_agents
            power = rng.random() < h.power_share
            rate = _uniform(rng, h.power_rate if power else h.casual_rate)
            lo, hi = h.power_favorites if power else h.casual_favorites
            favorites = rng.choice(cfg.n_targets, int(rng.integers(lo, hi + 1)), replace=False)
            fail = _uniform(rng, h.fail_prob)
            human = self.humans[i] if i < len(self.humans) else self.humans[int(rng.integers(len(self.humans)))]
            keys = _new_keys(crypto, rng)
            if rng.random() < h.sub_agent_share:  # human -> orchestrator agent -> sub-agent
                orchestrator = _new_keys(crypto, rng)
                parent = sign_link(
                    crypto, human.keys, orchestrator.public, scope=everything, budget=h.agent_budget, expiry=expiry
                )
                child = sign_link(
                    crypto,
                    orchestrator,
                    keys.public,
                    scope=scope_mask(favorites),
                    budget=h.agent_budget // 2,
                    expiry=expiry,
                )
                chain: Chain = (parent, child)
            else:
                chain = (
                    sign_link(
                        crypto, human.keys, keys.public, scope=scope_mask(favorites), budget=h.agent_budget, expiry=expiry
                    ),
                )
            join = int(rng.integers(h.newcomer_window[0], h.newcomer_window[1] + 1)) if newcomer else 0
            agent = Agent(
                Cls.NEWCOMER if newcomer else Cls.HONEST,
                keys,
                chain,
                Behavior(rate, favorites, fail),
                rng=agent_rngs[i],
                ip=int(rng.integers(h.n_public_ips)),
                join_tick=join,
                profile="power" if power else "casual",
            )
            self.honest.append(agent)
            self.by_pk[agent.pk] = agent

        self.attacker = Attacker(cfg, crypto, registry, ledger, np.random.default_rng(attack_seq), self._register)
        self.attacker.honest_humans = self.humans
        self.attacker.victims = [a for a in self.honest if a.cls == Cls.HONEST]

    def _register(self, agent: Agent) -> None:
        self.by_pk[agent.pk] = agent

    @property
    def attackers(self) -> list[Agent]:
        return [a for a in self.by_pk.values() if a.cls == Cls.ATTACKER]

    def generate(self, t: int) -> list[Request]:
        reqs: list[Request] = []
        n_targets = self.cfg.n_targets
        for agent in self.honest:
            if agent.join_tick <= t:
                reqs.extend(agent.requests(t, n_targets))
        reqs.extend(self.attacker.generate(t))
        return reqs

    def forge_invalid(self, reqs: list[Request]) -> None:
        """Violations scenario: give a share of attack requests invalid credentials.

        Regular messages are built and signed only when they reach the gateway (see
        ``AtelDefense.admit``), so each agent's ``seq`` follows arrival order.
        """
        share = self.cfg.attack.invalid_share
        if not share:
            return
        rng = self.misc_rng
        for r in reqs:
            if r.cls == Cls.ATTACKER and rng.random() < share:
                self.attacker.forge(r, self.ctx)

    def feedback(self, reqs: list[Request]) -> None:
        captured = []
        for r in reqs:
            decision = r.decision
            if decision is None or r.violation is not None:
                continue
            if r.cls == Cls.ATTACKER:
                self.attacker.observe(r)
            elif decision.authenticated:
                captured.append(r.msg)
        if self.cfg.attack.invalid_share and captured:
            self.attacker.capture(captured)

    def end_tick(self, t: int) -> None:
        self.attacker.end_tick(t)
