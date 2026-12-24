"""Admission policies compared in the simulation.

* ``NoDefense``: everything goes to the service.
* ``IpRateLimit``: a token bucket per source IP, the classic defense.
* ``AtelDefense``: the ATEL MEC gateway. The ablation switches turn off payments,
  the ML reputation updates, or reputation-ordered service.
"""

from __future__ import annotations

import numpy as np

from ..gateway import MecGateway, Verdict
from .agents import BLOCKED, AtelContext, Request


class Defense:
    name = "base"
    uses_atel = False

    def admit(self, reqs: list[Request], t: int) -> list[Request]:
        raise NotImplementedError

    def order(self, admitted: list[Request], rng: np.random.Generator) -> list[Request]:
        """Service order when demand exceeds capacity: random by default."""
        return [admitted[i] for i in rng.permutation(len(admitted))]

    def on_served(self, req: Request, t: int) -> None:
        pass

    def on_dropped(self, req: Request, t: int) -> None:
        pass

    def end_tick(self, t: int) -> list:
        return []


class NoDefense(Defense):
    name = "No defense"

    def admit(self, reqs: list[Request], t: int) -> list[Request]:
        return list(reqs)


class IpRateLimit(Defense):
    name = "IP rate limit"

    def __init__(self, rate: float, burst: float) -> None:
        self.rate = rate
        self.burst = burst
        self._buckets: dict[int, tuple[float, int]] = {}

    def admit(self, reqs: list[Request], t: int) -> list[Request]:
        admitted = []
        buckets, rate, burst = self._buckets, self.rate, self.burst
        for r in reqs:
            state = buckets.get(r.ip)
            tokens = burst if state is None else min(burst, state[0] + rate * (t - state[1]))
            if tokens >= 1.0:
                tokens -= 1.0
                admitted.append(r)
            else:
                r.status = BLOCKED
                r.reason = "ip_rate_limited"
            buckets[r.ip] = (tokens, t)
        return admitted


class AtelDefense(Defense):
    uses_atel = True

    def __init__(
        self,
        gateway: MecGateway,
        ctx: AtelContext,
        *,
        window: int,
        block_interval: int,
        use_rep_scheduling: bool = True,
        name: str = "ATEL",
    ) -> None:
        self.gateway = gateway
        self.ctx = ctx
        self.window = window
        self.block_interval = block_interval
        self.use_rep_scheduling = use_rep_scheduling
        self.name = name

    def admit(self, reqs: list[Request], t: int) -> list[Request]:
        admitted = []
        gateway, ctx = self.gateway, self.ctx
        for r in reqs:
            sender = r.sender
            if r.msg is None:  # sign on arrival, so seq follows arrival order
                sender.wrap(r, ctx)
            decision = gateway.handle(r.msg, t)
            if decision.verdict is Verdict.PAYMENT_REQUIRED and r.violation is None:
                r.challenged = True  # 402 Payment Required -> retry with a payment (one extra round trip)
                r.msg = sender.answer_402(r, ctx, decision.price)
                decision = gateway.handle(r.msg, t)
            r.decision = decision
            if r.violation is None:
                sender.on_decision(decision)  # the agent learns its tier from the response
            if decision.admitted:
                admitted.append(r)
            else:
                r.status = BLOCKED
                r.reason = decision.reason or decision.verdict.value
        return admitted

    def order(self, admitted: list[Request], rng: np.random.Generator) -> list[Request]:
        queue = super().order(admitted, rng)  # random tie-break
        if self.use_rep_scheduling:
            score = self.gateway.store.score
            queue.sort(key=lambda r: -score(r.msg.agent))
        return queue

    def on_served(self, req: Request, t: int) -> None:
        req.charged = self.gateway.on_served(req.msg, not req.valid, t)

    def on_dropped(self, req: Request, t: int) -> None:
        self.gateway.on_dropped(req.msg)

    def end_tick(self, t: int) -> list:
        changes = []
        if (t + 1) % self.window == 0:
            changes = self.gateway.end_window(t)
        if (t + 1) % self.block_interval == 0:
            self.gateway.seal_block(t)
        return changes
