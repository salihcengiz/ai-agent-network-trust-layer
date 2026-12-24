"""The MEC gateway: ATEL admission control next to the base station.

For every message, ``handle`` runs this pipeline, cheapest checks first:

1. Replay. ``seq`` must exceed the agent's last authenticated ``seq``. That state
   only advances after the signature checks out, so a forged message with a huge
   ``seq`` cannot lock the real agent out.
2. Delegation chain. Structural checks need no cryptography: registered root,
   linked issuers and subjects, attenuation, depth, expiry, and the target being in
   scope. A chain verified once is cached by hash, so later messages carry a
   32-byte reference instead.
3. Signatures. First the message signature, then, on first sight only, every
   chain link.
4. Tier, from the reputation store:
   * REJECT: blocked.
   * FREE: admitted at no cost.
   * PAID: must carry a valid payment authorization for the price. Without one,
     the answer is ``PAYMENT_REQUIRED`` (an x402-style 402). With one, the gateway
     checks the signature, the nonce, every link's delegation budget and the root
     wallet, then reserves the price.

Only authenticated messages feed the reputation features. Forged messages
therefore never affect the reputation of the agent they claim to come from.
Messages from the REJECT tier are still verified and observed, so an agent that
was wrongly demoted can recover by behaving well. Payments settle only when the
service actually serves the message.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from enum import Enum

from .delegation import Chain, ChainError, chain_hash, check_signatures, check_structure, in_scope
from .identity import CryptoProvider, OperatorRegistry
from .ledger import Ledger, account_id, verify_payment
from .message import AtelMessage
from .reputation import FeatureTracker, ReputationModel, ReputationStore, Tier

OPERATOR_ACCOUNT = account_id("mec-operator")


class Verdict(str, Enum):
    ADMIT_FREE = "admit_free"
    ADMIT_PAID = "admit_paid"
    PAYMENT_REQUIRED = "payment_required"
    BLOCK = "block"


class Reason(str, Enum):
    MALFORMED = "malformed"
    REPLAY = "replay"
    UNKNOWN_CHAIN = "unknown_chain_ref"
    OUT_OF_SCOPE = "target_out_of_scope"
    BAD_SIGNATURE = "bad_signature"
    LOW_REPUTATION = "low_reputation"
    BAD_PAYMENT = "bad_payment"
    PAYMENT_REPLAY = "payment_replay"
    INSUFFICIENT_FUNDS = "insufficient_funds"
    BUDGET_EXCEEDED = "delegation_budget_exceeded"


@dataclass(slots=True)
class Decision:
    verdict: Verdict
    authenticated: bool = False
    tier: Tier | None = None
    reason: str | None = None  # why the message was blocked
    price: int = 0  # micro-dollars: charged on serve (ADMIT_PAID) or asked for (PAYMENT_REQUIRED)

    @property
    def admitted(self) -> bool:
        return self.verdict is Verdict.ADMIT_FREE or self.verdict is Verdict.ADMIT_PAID


def _block(reason: Reason | ChainError, tier: Tier | None = None, authenticated: bool = False) -> Decision:
    return Decision(Verdict.BLOCK, authenticated, tier, reason.value)


@dataclass
class GatewayConfig:
    price: int = 1000  # micro-dollars per message in the PAID tier ($0.001)
    max_chain_depth: int = 3
    min_attempts: int = 3  # evidence needed before a reputation update
    use_payment: bool = True  # ablation switch: PAID tier admitted for free when False
    use_ml: bool = True  # ablation switch: scores never change when False


@dataclass(frozen=True, slots=True)
class _ChainInfo:
    agent: bytes
    root: bytes
    scope: int
    expiry: int
    link_ids: tuple[bytes, ...]
    budgets: tuple[int, ...]


def _chain_info(agent: bytes, chain: Chain) -> _ChainInfo:
    # Attenuation guarantees the last link is the tightest scope and expiry.
    return _ChainInfo(
        agent=agent,
        root=chain[0].issuer,
        scope=chain[-1].scope,
        expiry=chain[-1].expiry,
        link_ids=tuple(link.link_id for link in chain),
        budgets=tuple(link.budget for link in chain),
    )


@dataclass(frozen=True, slots=True)
class _Hold:
    wallet: bytes
    link_ids: tuple[bytes, ...]
    amount: int
    nonce: int


class MecGateway:
    def __init__(
        self,
        crypto: CryptoProvider,
        registry: OperatorRegistry,
        ledger: Ledger,
        model: ReputationModel | None,
        *,
        n_targets: int,
        config: GatewayConfig | None = None,
        store: ReputationStore | None = None,
        operator: bytes = OPERATOR_ACCOUNT,
    ) -> None:
        self.crypto = crypto
        self.registry = registry
        self.ledger = ledger
        self.model = model
        self.config = config or GatewayConfig()
        self.store = store or ReputationStore()
        self.tracker = FeatureTracker(n_targets)
        self.operator = operator
        self._last_seq: dict[bytes, int] = {}
        self._chains: dict[bytes, _ChainInfo] = {}
        self._link_spent: dict[bytes, int] = defaultdict(int)
        self._holds: dict[tuple[bytes, int], _Hold] = {}
        self.counts: Counter[str] = Counter()  # verdicts and block reasons

    # admission -----------------------------------------------------------------
    def handle(self, msg: AtelMessage, now: int) -> Decision:
        decision = self._handle(msg, now)
        self.counts[decision.reason or decision.verdict.value] += 1
        return decision

    def _handle(self, msg: AtelMessage, now: int) -> Decision:
        if msg.seq <= self._last_seq.get(msg.agent, 0):
            return _block(Reason.REPLAY)

        new_chain: tuple[bytes, Chain] | None = None
        if msg.chain is not None:
            ref = chain_hash(msg.chain)
            info = self._chains.get(ref)
            if info is None:
                error = check_structure(msg.chain, msg.agent, self.registry, self.config.max_chain_depth)
                if error is not None:
                    return _block(error)
                info = _chain_info(msg.agent, msg.chain)
                new_chain = (ref, msg.chain)
        elif msg.chain_ref is not None:
            info = self._chains.get(msg.chain_ref)
            if info is None:
                return _block(Reason.UNKNOWN_CHAIN)
        else:
            return _block(Reason.MALFORMED)
        if info.agent != msg.agent:
            return _block(ChainError.WRONG_AGENT)
        if now > info.expiry:
            return _block(ChainError.EXPIRED)
        if not in_scope(info.scope, msg.target):
            return _block(Reason.OUT_OF_SCOPE)

        if not self.crypto.verify(msg.agent, msg.signing_bytes(), msg.signature):
            return _block(Reason.BAD_SIGNATURE)
        if new_chain is not None:
            error = check_signatures(new_chain[1], self.crypto)
            if error is not None:
                return _block(error)
            self._chains[new_chain[0]] = info

        # Authenticated from here on.
        self._last_seq[msg.agent] = msg.seq
        decision = self._admission(msg, info)
        if decision.verdict is not Verdict.PAYMENT_REQUIRED:  # the paid retry is observed instead
            self.tracker.observe_attempt(msg.agent, msg.target, now)
        return decision

    def _admission(self, msg: AtelMessage, info: _ChainInfo) -> Decision:
        tier = self.store.tier(msg.agent)
        if tier is Tier.REJECT:
            return _block(Reason.LOW_REPUTATION, tier, authenticated=True)
        if tier is Tier.FREE:
            return Decision(Verdict.ADMIT_FREE, True, tier)
        if not self.config.use_payment:
            return Decision(Verdict.ADMIT_PAID, True, tier)

        price = self.config.price
        payment = msg.payment
        if payment is None:
            return Decision(Verdict.PAYMENT_REQUIRED, True, tier, price=price)
        if (
            payment.payee != self.operator
            or payment.amount < price
            or not verify_payment(self.crypto, msg.agent, payment)
        ):
            return _block(Reason.BAD_PAYMENT, tier, authenticated=True)
        for link_id, budget in zip(info.link_ids, info.budgets):
            if self._link_spent[link_id] + price > budget:
                return _block(Reason.BUDGET_EXCEEDED, tier, authenticated=True)
        error = self.ledger.reserve(info.root, msg.agent, payment.nonce, price)
        if error is not None:
            return Decision(Verdict.BLOCK, True, tier, error.value)
        for link_id in info.link_ids:
            self._link_spent[link_id] += price
        self._holds[(msg.agent, msg.seq)] = _Hold(info.root, info.link_ids, price, payment.nonce)
        return Decision(Verdict.ADMIT_PAID, True, tier, price=price)

    # outcomes ------------------------------------------------------------------
    def on_served(self, msg: AtelMessage, failed: bool, now: int) -> int:
        """The service handled the message. Settle any hold; return the amount charged."""
        hold = self._holds.pop((msg.agent, msg.seq), None)
        if hold is not None:
            self.ledger.settle(hold.wallet, msg.agent, self.operator, hold.amount, hold.nonce, now)
        self.tracker.observe_outcome(msg.agent, failed)
        return hold.amount if hold is not None else 0

    def on_dropped(self, msg: AtelMessage) -> None:
        """Admitted but not served (capacity): release the hold, no charge."""
        hold = self._holds.pop((msg.agent, msg.seq), None)
        if hold is not None:
            self.ledger.release(hold.wallet, hold.amount)
            for link_id in hold.link_ids:
                self._link_spent[link_id] -= hold.amount

    # periodic work ---------------------------------------------------------------
    def end_window(self, now: int) -> list[tuple[bytes, Tier, Tier]]:
        """Score agents with enough evidence; returns tier changes."""
        ids, X = self.tracker.collect(now, self.config.min_attempts)
        if not ids or not self.config.use_ml or self.model is None:
            return []
        return self.store.update(ids, self.model.p_malicious(X))

    def seal_block(self, now: int) -> None:
        self.ledger.seal_block(now)

    def score(self, agent: bytes) -> float:
        return self.store.score(agent)

    def spent(self, link_id: bytes) -> int:
        return self._link_spent.get(link_id, 0)

    @property
    def cached_chains(self) -> int:
        return len(self._chains)
