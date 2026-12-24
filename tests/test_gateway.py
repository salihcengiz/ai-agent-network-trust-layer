import itertools

import numpy as np
import pytest

from atel.delegation import chain_hash, scope_mask, sign_link
from atel.gateway import OPERATOR_ACCOUNT, GatewayConfig, MecGateway, Reason, Verdict
from atel.ledger import Ledger, account_id, sign_payment
from atel.message import AtelMessage, payload_digest, sign_message
from atel.reputation import ReputationModel, Tier

PRICE = 1000
TARGETS = [1, 2, 3]

# p_malicious rises with the failure-rate feature only.
FAILURE_MODEL = ReputationModel(np.zeros(3), np.ones(3), np.array([0.0, 0.0, 30.0]), -6.0)


class Client:
    """A test agent that builds and signs ATEL messages."""

    def __init__(self, crypto, keys, chain):
        self.crypto, self.keys, self.chain = crypto, keys, chain
        self.seq = itertools.count(1)
        self.nonce = itertools.count(1)
        self.chain_sent = False

    def message(self, target=1, *, pay=False, tick=0, payee=OPERATOR_ACCOUNT, amount=PRICE):
        seq = next(self.seq)
        msg = AtelMessage(self.keys.public, seq, tick, target, payload_digest(self.keys.public, seq, target))
        if self.chain_sent:
            msg.chain_ref = chain_hash(self.chain)
        else:
            msg.chain = self.chain
            self.chain_sent = True
        if pay:
            msg.payment = sign_payment(self.crypto, self.keys, payee, amount, next(self.nonce))
        return sign_message(self.crypto, self.keys, msg)


@pytest.fixture
def world(crypto, keygen, registry):
    ledger = Ledger()
    gateway = MecGateway(
        crypto, registry, ledger, FAILURE_MODEL, n_targets=20, config=GatewayConfig(price=PRICE, min_attempts=1)
    )
    human = keygen()
    registry.register(human.public, "alice")
    ledger.mint(human.public, 10 * PRICE)

    def client(*, budget=5 * PRICE, expiry=1000, sub_agent=False):
        agent = keygen()
        link = sign_link(crypto, human, agent.public, scope=scope_mask(TARGETS), budget=budget, expiry=expiry)
        if not sub_agent:
            return Client(crypto, agent, (link,))
        sub = keygen()
        child = sign_link(crypto, agent, sub.public, scope=scope_mask([1]), budget=budget // 2, expiry=expiry)
        return Client(crypto, sub, (link, child))

    return gateway, ledger, human, client


def test_new_agent_must_pay_then_is_charged_on_serve(world):
    gateway, ledger, human, client = world
    alice = client()
    first = gateway.handle(alice.message(), now=0)
    assert first.verdict is Verdict.PAYMENT_REQUIRED and first.price == PRICE and first.tier is Tier.PAID
    paid_msg = alice.message(pay=True)
    paid = gateway.handle(paid_msg, now=0)
    assert paid.verdict is Verdict.ADMIT_PAID
    assert ledger.available(human.public) == 9 * PRICE  # reserved, not yet settled
    assert gateway.on_served(paid_msg, failed=False, now=0) == PRICE
    assert ledger.balance(human.public) == 9 * PRICE
    assert ledger.balance(OPERATOR_ACCOUNT) == PRICE


def test_dropped_paid_message_is_not_charged(world):
    gateway, ledger, human, client = world
    alice = client()
    msg = alice.message(pay=True)
    assert gateway.handle(msg, now=0).verdict is Verdict.ADMIT_PAID
    gateway.on_dropped(msg)
    assert ledger.balance(human.public) == ledger.available(human.public) == 10 * PRICE
    assert gateway.spent(alice.chain[0].link_id) == 0


def test_free_and_reject_tiers(world):
    gateway, ledger, human, client = world
    alice, mallory = client(), client()
    gateway.store.set(alice.keys.public, 0.9)
    gateway.store.set(mallory.keys.public, 0.1)
    assert gateway.handle(alice.message(), now=0).verdict is Verdict.ADMIT_FREE
    blocked = gateway.handle(mallory.message(pay=True), now=0)
    assert blocked.verdict is Verdict.BLOCK and blocked.reason == Reason.LOW_REPUTATION.value
    assert blocked.authenticated
    assert ledger.balance(human.public) == 10 * PRICE


def test_replay_is_rejected(world):
    gateway, _, _, client = world
    alice = client()
    gateway.store.set(alice.keys.public, 0.9)
    msg = alice.message()
    assert gateway.handle(msg, now=0).admitted
    assert gateway.handle(msg, now=1).reason == Reason.REPLAY.value


def test_forged_message_does_not_advance_seq_or_touch_reputation(world):
    gateway, _, _, client = world
    alice = client()
    gateway.store.set(alice.keys.public, 0.9)
    assert gateway.handle(alice.message(), now=0).admitted  # chain now cached
    forged = AtelMessage(alice.keys.public, 10**9, 0, 1, bytes(32), chain_ref=chain_hash(alice.chain))
    forged.signature = bytes(64)
    for _ in range(5):
        assert gateway.handle(forged, now=0).reason == Reason.BAD_SIGNATURE.value
    assert gateway.handle(alice.message(), now=0).admitted  # real seq 2 still accepted
    ids, X = gateway.tracker.collect(now=0, min_attempts=1)
    assert ids == [alice.keys.public] and X.shape == (1, 3)  # only the two genuine attempts count
    assert gateway.score(alice.keys.public) == 0.9


def test_chain_reference_requires_cached_chain(world):
    gateway, _, _, client = world
    alice = client()
    alice.chain_sent = True  # skip the full chain on first contact
    assert gateway.handle(alice.message(), now=0).reason == Reason.UNKNOWN_CHAIN.value


def test_sub_agent_chain_and_scope(world):
    gateway, _, _, client = world
    sub = client(sub_agent=True)
    gateway.store.set(sub.keys.public, 0.9)
    assert gateway.handle(sub.message(target=1), now=0).admitted
    assert gateway.handle(sub.message(target=2), now=0).reason == Reason.OUT_OF_SCOPE.value


def test_expired_delegation(world):
    gateway, _, _, client = world
    alice = client(expiry=5)
    gateway.store.set(alice.keys.public, 0.9)
    assert gateway.handle(alice.message(), now=5).admitted
    assert gateway.handle(alice.message(), now=6).reason == "delegation_expired"


def test_unregistered_root(crypto, keygen, world):
    gateway, _, _, _ = world
    stranger, agent = keygen(), keygen()
    link = sign_link(crypto, stranger, agent.public, scope=scope_mask(TARGETS), budget=PRICE, expiry=100)
    msg = Client(crypto, agent, (link,)).message()
    assert gateway.handle(msg, now=0).reason == "unregistered_root"


def test_delegation_budget_caps_spending(world):
    gateway, _, _, client = world
    alice = client(budget=2 * PRICE)
    for _ in range(2):
        msg = alice.message(pay=True)
        assert gateway.handle(msg, now=0).verdict is Verdict.ADMIT_PAID
        gateway.on_served(msg, failed=False, now=0)
    assert gateway.handle(alice.message(pay=True), now=0).reason == Reason.BUDGET_EXCEEDED.value


def test_sub_agent_spending_counts_against_parent_link(world):
    gateway, _, _, client = world
    sub = client(budget=4 * PRICE, sub_agent=True)  # sub-agent link budget = 2 * PRICE
    for _ in range(2):
        msg = sub.message(pay=True)
        assert gateway.handle(msg, now=0).verdict is Verdict.ADMIT_PAID
        gateway.on_served(msg, failed=False, now=0)
    assert gateway.spent(sub.chain[0].link_id) == 2 * PRICE
    assert gateway.handle(sub.message(pay=True), now=0).reason == Reason.BUDGET_EXCEEDED.value


def test_insufficient_funds(world):
    gateway, ledger, human, client = world
    alice = client(budget=100 * PRICE)
    for _ in range(10):
        msg = alice.message(pay=True)
        assert gateway.handle(msg, now=0).verdict is Verdict.ADMIT_PAID
        gateway.on_served(msg, failed=False, now=0)
    assert ledger.balance(human.public) == 0
    assert gateway.handle(alice.message(pay=True), now=0).reason == Reason.INSUFFICIENT_FUNDS.value


@pytest.mark.parametrize("kwargs", [dict(amount=PRICE - 1), dict(payee=account_id("someone-else"))])
def test_bad_payment(world, kwargs):
    gateway, _, _, client = world
    alice = client()
    assert gateway.handle(alice.message(pay=True, **kwargs), now=0).reason == Reason.BAD_PAYMENT.value


def test_payment_ablation_admits_paid_tier_for_free(crypto, registry, keygen):
    ledger = Ledger()
    gateway = MecGateway(crypto, registry, ledger, None, n_targets=20, config=GatewayConfig(use_payment=False))
    human, agent = keygen(), keygen()
    registry.register(human.public, "bob")
    link = sign_link(crypto, human, agent.public, scope=scope_mask(TARGETS), budget=0, expiry=100)
    decision = gateway.handle(Client(crypto, agent, (link,)).message(), now=0)
    assert decision.verdict is Verdict.ADMIT_PAID and decision.price == 0


def test_reputation_window_promotes_good_and_demotes_bad(world):
    gateway, _, _, client = world
    good, bad = client(budget=100 * PRICE), client(budget=100 * PRICE)
    gateway.store.set(good.keys.public, 0.7)
    gateway.store.set(bad.keys.public, 0.4)
    for agent, failed in ((good, False), (bad, True)):
        for _ in range(5):
            msg = agent.message(pay=True)
            assert gateway.handle(msg, now=0).admitted
            gateway.on_served(msg, failed=failed, now=0)
    changes = gateway.end_window(now=4)
    assert gateway.store.tier(good.keys.public) is Tier.FREE
    assert gateway.store.tier(bad.keys.public) is Tier.REJECT
    assert {c[0] for c in changes} == {good.keys.public, bad.keys.public}
