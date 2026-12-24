"""Protocol overhead: header sizes and gateway CPU cost with real Ed25519.

Header sizes are exact (computed from the wire format). CPU times are measured on
this machine: one call to ``MecGateway.handle`` per message, with the delegation
chain already cached (the steady state) or not (first contact).
"""

from __future__ import annotations

import platform
import time

import numpy as np

from ..delegation import chain_hash, scope_mask, sign_link
from ..gateway import GatewayConfig, MecGateway
from ..identity import Ed25519Crypto, OperatorRegistry
from ..ledger import Ledger, sign_payment
from ..message import AtelMessage, header_size, payload_digest, sign_message
from .defenses import IpRateLimit


def header_table(payload_bytes: int = 1024) -> list[dict]:
    rows = [
        ("First contact, 1-link chain", dict(chain_links=1)),
        ("First contact, 2-link chain (sub-agent)", dict(chain_links=2)),
        ("Cached chain, FREE tier", dict(chain_ref=True)),
        ("Cached chain + payment, PAID tier", dict(chain_ref=True, payment=True)),
    ]
    return [
        {"message": name, "bytes": header_size(**kw), "pct_of_payload": 100 * header_size(**kw) / payload_bytes}
        for name, kw in rows
    ]


def _median_us(samples: list[float]) -> float:
    return float(np.median(samples) * 1e6)


def benchmark(n: int = 2000, seed: int = 1) -> dict:
    """Median microseconds per operation, measured with real Ed25519."""
    crypto = Ed25519Crypto()
    rng = np.random.default_rng(seed)
    registry, ledger = OperatorRegistry(), Ledger()
    gateway = MecGateway(crypto, registry, ledger, None, n_targets=20, config=GatewayConfig(use_ml=False))
    human = crypto.keypair_from_seed(rng.bytes(32))
    registry.register(human.public, "bench")
    ledger.mint(human.public, 10**12)
    scope = scope_mask(range(20))

    def new_agent(two_links: bool = False):
        agent = crypto.keypair_from_seed(rng.bytes(32))
        if not two_links:
            return agent, (sign_link(crypto, human, agent.public, scope=scope, budget=10**12, expiry=10**9),)
        mid = crypto.keypair_from_seed(rng.bytes(32))
        parent = sign_link(crypto, human, mid.public, scope=scope, budget=10**12, expiry=10**9)
        return agent, (parent, sign_link(crypto, mid, agent.public, scope=scope, budget=10**12, expiry=10**9))

    def message(agent, seq, chain=None, ref=None, pay=False):
        msg = AtelMessage(agent.public, seq, 0, 1, payload_digest(agent.public, seq, 1), chain=chain, chain_ref=ref)
        if pay:
            msg.payment = sign_payment(crypto, agent, gateway.operator, gateway.config.price, seq)
        return msg

    # primitives
    kp = crypto.keypair_from_seed(rng.bytes(32))
    data = bytes(200)
    sign_t, verify_t = [], []
    for _ in range(n):
        t0 = time.perf_counter()
        sig = crypto.sign(kp, data)
        t1 = time.perf_counter()
        crypto.verify(kp.public, data, sig)
        t2 = time.perf_counter()
        sign_t.append(t1 - t0)
        verify_t.append(t2 - t1)

    def timed_handle(msgs, after=None) -> list[float]:
        out = []
        for msg in msgs:
            t0 = time.perf_counter()
            decision = gateway.handle(msg, 0)
            if after is not None:
                after(msg, decision)
            out.append(time.perf_counter() - t0)
        return out

    # steady state, FREE tier: message signature only (chain cached)
    agent, chain = new_agent()
    gateway.store.set(agent.public, 0.9)
    assert gateway.handle(sign_message(crypto, agent, message(agent, 1, chain=chain)), 0).admitted
    ref = chain_hash(chain)
    free_msgs = [sign_message(crypto, agent, message(agent, s, ref=ref)) for s in range(2, n + 2)]
    free_t = timed_handle(free_msgs)

    # steady state, PAID tier: message + payment signatures, reserve and settle
    agent, chain = new_agent()
    assert gateway.handle(sign_message(crypto, agent, message(agent, 1, chain=chain, pay=True)), 0).admitted
    ref = chain_hash(chain)
    paid_msgs = [sign_message(crypto, agent, message(agent, s, ref=ref, pay=True)) for s in range(2, n + 2)]
    paid_t = timed_handle(paid_msgs, after=lambda m, d: gateway.on_served(m, False, 0))

    # first contact with a 2-link chain: message + 2 link signatures + structure checks
    firsts = []
    for _ in range(min(n, 500)):
        agent, chain = new_agent(two_links=True)
        firsts.append(sign_message(crypto, agent, message(agent, 1, chain=chain)))
    first_t = timed_handle(firsts)

    # client side: building and signing one message with a payment
    client_t = []
    for s in range(n):
        t0 = time.perf_counter()
        sign_message(crypto, kp, message(kp, s + 1, ref=bytes(32), pay=True))
        client_t.append(time.perf_counter() - t0)

    # baseline: one IP token-bucket check
    limiter = IpRateLimit(10.0, 20.0)

    class _Req:
        __slots__ = ("ip", "status", "reason")

        def __init__(self, ip):
            self.ip, self.status, self.reason = ip, 0, None

    reqs = [_Req(int(i)) for i in rng.integers(0, 5000, n)]
    t0 = time.perf_counter()
    limiter.admit(reqs, 0)
    iprl_us = (time.perf_counter() - t0) / n * 1e6

    gateway_us = {
        "free_cached": _median_us(free_t),
        "paid_cached": _median_us(paid_t),
        "first_contact_2_links": _median_us(first_t),
    }
    return {
        "machine": f"{platform.machine()} / Python {platform.python_version()}",
        "ed25519_sign_us": _median_us(sign_t),
        "ed25519_verify_us": _median_us(verify_t),
        "gateway_us": gateway_us,
        "gateway_msgs_per_sec_per_core": {k: 1e6 / v for k, v in gateway_us.items()},
        "client_sign_paid_message_us": _median_us(client_t),
        "ip_rate_limit_us": iprl_us,
    }
