"""Signed delegation chains: human -> agent -> (optional) sub-agent.

Each link states: "issuer lets subject act on its behalf, for these targets,
spending at most this budget from the root's wallet, until this tick". A link can
only narrow what its parent allowed (attenuation), so the last link of a valid
chain is always the tightest one.
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass
from enum import Enum
from typing import Iterable

from .identity import SIGNATURE_SIZE, CryptoProvider, KeyPair, OperatorRegistry

# issuer (32) | subject (32) | scope bitmask (u32) | budget in micro-dollars (u64) | expiry tick (u64)
_LINK_BODY = struct.Struct("!32s32sIQQ")
LINK_SIZE = _LINK_BODY.size + SIGNATURE_SIZE  # 148 bytes on the wire
MAX_SCOPE = 0xFFFFFFFF  # one bit per service target, up to 32 targets
_DOMAIN = b"ATEL-DELEGATION-v1"


def scope_mask(targets: Iterable[int]) -> int:
    """Bitmask allowing exactly the given service targets."""
    mask = 0
    for target in targets:
        mask |= 1 << int(target)
    return mask


def in_scope(mask: int, target: int) -> bool:
    return (mask >> target) & 1 == 1


@dataclass(frozen=True, slots=True)
class DelegationLink:
    issuer: bytes
    subject: bytes
    scope: int
    budget: int  # micro-dollars
    expiry: int  # last tick at which the link is valid
    signature: bytes

    def body(self) -> bytes:
        return _LINK_BODY.pack(self.issuer, self.subject, self.scope, self.budget, self.expiry)

    def encode(self) -> bytes:
        return self.body() + self.signature

    @property
    def link_id(self) -> bytes:
        """Stable identifier used to track how much of the link's budget is spent."""
        return hashlib.blake2b(self.encode(), digest_size=16).digest()


Chain = tuple[DelegationLink, ...]


def sign_link(
    crypto: CryptoProvider,
    issuer: KeyPair,
    subject: bytes,
    *,
    scope: int,
    budget: int,
    expiry: int,
) -> DelegationLink:
    body = _LINK_BODY.pack(issuer.public, subject, scope, budget, expiry)
    return DelegationLink(issuer.public, subject, scope, budget, expiry, crypto.sign(issuer, _DOMAIN + body))


def encode_chain(chain: Chain) -> bytes:
    return bytes([len(chain)]) + b"".join(link.encode() for link in chain)


def chain_size(n_links: int) -> int:
    return 1 + n_links * LINK_SIZE


def chain_hash(chain: Chain) -> bytes:
    """32-byte digest a gateway uses to cache a verified chain."""
    digest = hashlib.sha256()
    for link in chain:
        digest.update(link.encode())
    return digest.digest()


class ChainError(str, Enum):
    EMPTY = "empty_chain"
    TOO_DEEP = "chain_too_deep"
    UNREGISTERED_ROOT = "unregistered_root"
    BROKEN_CHAIN = "broken_chain"
    WRONG_AGENT = "chain_not_for_agent"
    SCOPE_ESCALATION = "scope_escalation"
    BUDGET_ESCALATION = "budget_escalation"
    EXPIRY_ESCALATION = "expiry_escalation"
    BAD_LINK_SIGNATURE = "bad_link_signature"
    EXPIRED = "delegation_expired"


def check_structure(
    chain: Chain, agent: bytes, registry: OperatorRegistry, max_depth: int = 3
) -> ChainError | None:
    """Cheap checks that need no cryptography. ``None`` means the structure is valid."""
    if not chain:
        return ChainError.EMPTY
    if len(chain) > max_depth:
        return ChainError.TOO_DEEP
    if not registry.is_registered(chain[0].issuer):
        return ChainError.UNREGISTERED_ROOT
    for parent, child in zip(chain, chain[1:]):
        if child.issuer != parent.subject:
            return ChainError.BROKEN_CHAIN
        if child.scope & ~parent.scope:
            return ChainError.SCOPE_ESCALATION
        if child.budget > parent.budget:
            return ChainError.BUDGET_ESCALATION
        if child.expiry > parent.expiry:
            return ChainError.EXPIRY_ESCALATION
    if chain[-1].subject != agent:
        return ChainError.WRONG_AGENT
    return None


def check_signatures(chain: Chain, crypto: CryptoProvider) -> ChainError | None:
    for link in chain:
        if not crypto.verify(link.issuer, _DOMAIN + link.body(), link.signature):
            return ChainError.BAD_LINK_SIGNATURE
    return None


def verify_chain(
    chain: Chain,
    agent: bytes,
    now: int,
    registry: OperatorRegistry,
    crypto: CryptoProvider,
    max_depth: int = 3,
) -> ChainError | None:
    """Full validation of ``chain`` for ``agent`` at tick ``now``. ``None`` means valid."""
    error = check_structure(chain, agent, registry, max_depth)
    if error is not None:
        return error
    if now > chain[-1].expiry:
        return ChainError.EXPIRED
    return check_signatures(chain, crypto)
