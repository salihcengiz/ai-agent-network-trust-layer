"""Payments: x402-style payment authorizations and a simulated ledger.

The ledger stands in for a stablecoin chain. Wallets belong to registered humans.
An agent spends from the wallet at the root of its delegation chain by signing a
``PaymentAuthorization``; the delegation budgets cap how much it may spend.

The gateway follows the x402 verify-then-settle pattern: it reserves the price
when it admits a paid message and settles only if the message is actually served.
A message dropped for lack of capacity is not charged. Settled payments collect in
a mempool, and ``seal_block`` periodically commits them to a hash-linked block.
Amounts are integer micro-dollars (1 USD = 1_000_000).
"""

from __future__ import annotations

import hashlib
import struct
from collections import defaultdict
from dataclasses import dataclass
from enum import Enum

from .identity import SIGNATURE_SIZE, CryptoProvider, KeyPair

MICRO = 1_000_000  # micro-dollars per dollar

# payee account (16) | amount in micro-dollars (u64) | nonce (u64)
_PAYMENT_BODY = struct.Struct("!16sQQ")
PAYMENT_SIZE = _PAYMENT_BODY.size + SIGNATURE_SIZE  # 96 bytes on the wire
_DOMAIN = b"ATEL-PAY-v1"

_TX = struct.Struct("!32s32s16sQQQ")
_BLOCK_HEADER = struct.Struct("!QQ32s32sI")


def account_id(name: str) -> bytes:
    """16-byte ledger account id for a named party, e.g. the gateway operator."""
    return hashlib.blake2b(name.encode(), digest_size=16).digest()


@dataclass(frozen=True, slots=True)
class PaymentAuthorization:
    """Signed by the paying agent; the payer is the message's agent key."""

    payee: bytes
    amount: int
    nonce: int
    signature: bytes

    def body(self) -> bytes:
        return _PAYMENT_BODY.pack(self.payee, self.amount, self.nonce)

    def encode(self) -> bytes:
        return self.body() + self.signature


def sign_payment(
    crypto: CryptoProvider, payer: KeyPair, payee: bytes, amount: int, nonce: int
) -> PaymentAuthorization:
    body = _PAYMENT_BODY.pack(payee, amount, nonce)
    return PaymentAuthorization(payee, amount, nonce, crypto.sign(payer, _DOMAIN + payer.public + body))


def verify_payment(crypto: CryptoProvider, payer: bytes, auth: PaymentAuthorization) -> bool:
    return crypto.verify(payer, _DOMAIN + payer + auth.body(), auth.signature)


@dataclass(frozen=True, slots=True)
class Transaction:
    wallet: bytes  # debited wallet: the human at the root of the agent's chain
    agent: bytes  # agent that signed the authorization
    payee: bytes
    amount: int
    nonce: int
    tick: int

    def encode(self) -> bytes:
        return _TX.pack(self.wallet, self.agent, self.payee, self.amount, self.nonce, self.tick)


@dataclass(frozen=True, slots=True)
class Block:
    height: int
    tick: int
    prev_hash: bytes
    tx_root: bytes
    n_tx: int
    hash: bytes


def _tx_root(txs: tuple[Transaction, ...]) -> bytes:
    digest = hashlib.sha256()
    for tx in txs:
        digest.update(tx.encode())
    return digest.digest()


def _block_hash(height: int, tick: int, prev_hash: bytes, tx_root: bytes, n_tx: int) -> bytes:
    return hashlib.sha256(_BLOCK_HEADER.pack(height, tick, prev_hash, tx_root, n_tx)).digest()


class LedgerError(str, Enum):
    INSUFFICIENT_FUNDS = "insufficient_funds"
    NONCE_REUSED = "payment_replay"


class Ledger:
    """In-memory ledger with reservations and a hash-linked chain of blocks."""

    def __init__(self) -> None:
        self._balances: dict[bytes, int] = defaultdict(int)
        self._reserved: dict[bytes, int] = defaultdict(int)
        self._nonces: set[tuple[bytes, int]] = set()
        self._mempool: list[Transaction] = []
        genesis_root = _tx_root(())
        genesis = Block(0, 0, bytes(32), genesis_root, 0, _block_hash(0, 0, bytes(32), genesis_root, 0))
        self.blocks: list[Block] = [genesis]
        self._block_txs: list[tuple[Transaction, ...]] = [()]
        self.total_settled = 0

    # wallets -----------------------------------------------------------------
    def mint(self, wallet: bytes, amount: int) -> None:
        self._balances[wallet] += amount

    def balance(self, wallet: bytes) -> int:
        return self._balances.get(wallet, 0)

    def available(self, wallet: bytes) -> int:
        return self._balances.get(wallet, 0) - self._reserved.get(wallet, 0)

    # payments ----------------------------------------------------------------
    def reserve(self, wallet: bytes, agent: bytes, nonce: int, amount: int) -> LedgerError | None:
        """Hold ``amount`` for a payment. The nonce is burnt even if the hold is later released."""
        if (agent, nonce) in self._nonces:
            return LedgerError.NONCE_REUSED
        if self.available(wallet) < amount:
            return LedgerError.INSUFFICIENT_FUNDS
        self._nonces.add((agent, nonce))
        self._reserved[wallet] += amount
        return None

    def release(self, wallet: bytes, amount: int) -> None:
        self._reserved[wallet] -= amount

    def settle(self, wallet: bytes, agent: bytes, payee: bytes, amount: int, nonce: int, tick: int) -> None:
        self._reserved[wallet] -= amount
        self._balances[wallet] -= amount
        self._balances[payee] += amount
        self.total_settled += amount
        self._mempool.append(Transaction(wallet, agent, payee, amount, nonce, tick))

    # blocks ------------------------------------------------------------------
    def seal_block(self, tick: int) -> Block | None:
        """Commit pending transactions to a new block linked to the previous one."""
        if not self._mempool:
            return None
        txs = tuple(self._mempool)
        self._mempool.clear()
        prev = self.blocks[-1]
        height = prev.height + 1
        root = _tx_root(txs)
        block = Block(height, tick, prev.hash, root, len(txs), _block_hash(height, tick, prev.hash, root, len(txs)))
        self.blocks.append(block)
        self._block_txs.append(txs)
        return block

    def block_transactions(self, height: int) -> tuple[Transaction, ...]:
        return self._block_txs[height]

    def verify_chain(self) -> bool:
        """Recompute every block hash and link; False if anything was tampered with."""
        for i, block in enumerate(self.blocks):
            txs = self._block_txs[i]
            if block.n_tx != len(txs) or block.tx_root != _tx_root(txs):
                return False
            expected = _block_hash(block.height, block.tick, block.prev_hash, block.tx_root, block.n_tx)
            if block.hash != expected:
                return False
            if i > 0 and block.prev_hash != self.blocks[i - 1].hash:
                return False
        return True

    @property
    def pending(self) -> int:
        return len(self._mempool)
