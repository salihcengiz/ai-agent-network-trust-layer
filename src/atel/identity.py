"""Identities: key pairs, signatures and the operator's registry of human roots.

Two crypto providers share one interface:

* ``Ed25519Crypto`` uses real Ed25519 signatures from the ``cryptography`` package.
  The main experiment and every overhead measurement use it.
* ``FastSimCrypto`` is a simulation-only stand-in built on keyed BLAKE2b. Its
  "public key" doubles as the MAC key, so it is NOT a signature scheme: anyone
  holding a public key could forge. It exists so that parameter sweeps run fast.
  All verification logic around it is identical, and the simulated attacker never
  exploits the shortcut (forgeries in the simulation are random bytes).

Keys are derived from 32-byte seeds so that simulation runs are reproducible.
A real deployment would generate keys from OS randomness instead.
"""

from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass, field
from typing import Any, Protocol

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

PUBLIC_KEY_SIZE = 32
SIGNATURE_SIZE = 64


@dataclass(frozen=True)
class KeyPair:
    """A signing key pair. Only ``public`` ever goes on the wire."""

    public: bytes
    private: Any = field(repr=False, compare=False)


class CryptoProvider(Protocol):
    """Signature scheme used by agents, humans and the gateway."""

    name: str

    def keypair_from_seed(self, seed: bytes) -> KeyPair: ...

    def sign(self, keypair: KeyPair, data: bytes) -> bytes: ...

    def verify(self, public_key: bytes, data: bytes, signature: bytes) -> bool: ...


class Ed25519Crypto:
    """Real Ed25519 signatures (RFC 8032) via OpenSSL."""

    name = "ed25519"

    def __init__(self) -> None:
        # Parsed public keys, so repeated verifications skip decoding.
        self._public_keys: dict[bytes, Ed25519PublicKey | None] = {}

    def keypair_from_seed(self, seed: bytes) -> KeyPair:
        private = Ed25519PrivateKey.from_private_bytes(seed)
        public = private.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
        return KeyPair(public, private)

    def sign(self, keypair: KeyPair, data: bytes) -> bytes:
        return keypair.private.sign(data)

    def verify(self, public_key: bytes, data: bytes, signature: bytes) -> bool:
        key = self._public_keys.get(public_key, ...)
        if key is ...:
            try:
                key = Ed25519PublicKey.from_public_bytes(public_key)
            except ValueError:
                key = None
            self._public_keys[public_key] = key
        if key is None:
            return False
        try:
            key.verify(signature, data)
        except InvalidSignature:
            return False
        return True


class FastSimCrypto:
    """Simulation-only keyed-BLAKE2b stand-in for Ed25519 (see module docstring)."""

    name = "fast-sim"

    def keypair_from_seed(self, seed: bytes) -> KeyPair:
        public = hashlib.blake2b(seed, digest_size=PUBLIC_KEY_SIZE, person=b"atel-sim-key").digest()
        return KeyPair(public, public)

    def sign(self, keypair: KeyPair, data: bytes) -> bytes:
        return hashlib.blake2b(data, key=keypair.private, digest_size=SIGNATURE_SIZE).digest()

    def verify(self, public_key: bytes, data: bytes, signature: bytes) -> bool:
        if len(public_key) != PUBLIC_KEY_SIZE:
            return False
        expected = hashlib.blake2b(data, key=public_key, digest_size=SIGNATURE_SIZE).digest()
        return hmac.compare_digest(expected, signature)


def make_crypto(name: str) -> CryptoProvider:
    """Return a crypto provider by name: ``"ed25519"`` or ``"fast"``."""
    if name in ("ed25519", "real"):
        return Ed25519Crypto()
    if name in ("fast", "fast-sim"):
        return FastSimCrypto()
    raise ValueError(f"unknown crypto provider: {name!r}")


def short_id(public_key: bytes) -> str:
    """A short printable handle for a key, for logs and plots."""
    return public_key[:4].hex()


class OperatorRegistry:
    """Human (subscriber) root keys registered by the mobile operator.

    Think of each entry as bound to a SIM/eSIM. Agent keys are free to create and
    are never registered; every delegation chain must start at a registered human,
    so every agent is accountable to a real subscriber.
    """

    def __init__(self) -> None:
        self._subscribers: dict[bytes, str] = {}

    def register(self, public_key: bytes, subscriber: str) -> None:
        self._subscribers[public_key] = subscriber

    def is_registered(self, public_key: bytes) -> bool:
        return public_key in self._subscribers

    def subscriber(self, public_key: bytes) -> str | None:
        return self._subscribers.get(public_key)

    def __len__(self) -> int:
        return len(self._subscribers)
