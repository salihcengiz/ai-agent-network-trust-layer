"""The ATEL header and its compact binary encoding.

Wire layout (big-endian):

    version u8 | flags u8 | agent public key 32 | seq u64 | tick u64 | target u16
    | payload hash 32
    | [full delegation chain: n u8 + n * 148]   if FLAG_CHAIN
    | [chain reference: 32]                     if FLAG_CHAIN_REF
    | [payment authorization: 96]               if FLAG_PAYMENT
    | signature 64

The agent signs everything before the signature, so the chain, or its reference,
and any payment are bound to this exact message. ``seq`` must strictly increase
per agent, which is what stops replays.

The reputation score is NOT carried in the header. A self-reported score cannot be
trusted, so the gateway looks it up. A gateway-signed reputation token, for agents
roaming between gateways, is future work.
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass

from .delegation import Chain, chain_size, encode_chain
from .identity import SIGNATURE_SIZE, CryptoProvider, KeyPair
from .ledger import PAYMENT_SIZE, PaymentAuthorization

VERSION = 1
FLAG_CHAIN = 0x01
FLAG_CHAIN_REF = 0x02
FLAG_PAYMENT = 0x04

_BASE = struct.Struct("!BB32sQQH32s")
BASE_SIZE = _BASE.size + SIGNATURE_SIZE  # 148 bytes
CHAIN_REF_SIZE = 32
_DOMAIN = b"ATEL-MSG-v1"


def header_size(*, chain_links: int = 0, chain_ref: bool = False, payment: bool = False) -> int:
    """Size in bytes of an ATEL header with the given optional parts."""
    size = BASE_SIZE
    if chain_links:
        size += chain_size(chain_links)
    elif chain_ref:
        size += CHAIN_REF_SIZE
    if payment:
        size += PAYMENT_SIZE
    return size


def payload_digest(agent: bytes, seq: int, target: int) -> bytes:
    """Stand-in for the hash of the application payload, which the simulation does not model."""
    return hashlib.blake2b(agent + seq.to_bytes(8, "big") + target.to_bytes(2, "big"), digest_size=32).digest()


@dataclass(slots=True)
class AtelMessage:
    agent: bytes
    seq: int
    tick: int
    target: int
    payload_hash: bytes
    chain: Chain | None = None
    chain_ref: bytes | None = None
    payment: PaymentAuthorization | None = None
    signature: bytes = b""

    @property
    def flags(self) -> int:
        flags = 0
        if self.chain is not None:
            flags |= FLAG_CHAIN
        elif self.chain_ref is not None:
            flags |= FLAG_CHAIN_REF
        if self.payment is not None:
            flags |= FLAG_PAYMENT
        return flags

    def _unsigned(self) -> bytes:
        parts = [_BASE.pack(VERSION, self.flags, self.agent, self.seq, self.tick, self.target, self.payload_hash)]
        if self.chain is not None:
            parts.append(encode_chain(self.chain))
        elif self.chain_ref is not None:
            parts.append(self.chain_ref)
        if self.payment is not None:
            parts.append(self.payment.encode())
        return b"".join(parts)

    def signing_bytes(self) -> bytes:
        return _DOMAIN + self._unsigned()

    def encode(self) -> bytes:
        return self._unsigned() + self.signature

    def wire_size(self) -> int:
        return header_size(
            chain_links=len(self.chain) if self.chain is not None else 0,
            chain_ref=self.chain_ref is not None,
            payment=self.payment is not None,
        )


def sign_message(crypto: CryptoProvider, keypair: KeyPair, msg: AtelMessage) -> AtelMessage:
    msg.signature = crypto.sign(keypair, msg.signing_bytes())
    return msg
