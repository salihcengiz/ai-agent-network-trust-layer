import itertools

import pytest

from atel.identity import Ed25519Crypto, FastSimCrypto, KeyPair, OperatorRegistry


@pytest.fixture(params=["ed25519", "fast"])
def crypto(request):
    return Ed25519Crypto() if request.param == "ed25519" else FastSimCrypto()


@pytest.fixture
def keygen(crypto):
    """Deterministic key pairs: keygen() returns a fresh key each call."""
    counter = itertools.count(1)

    def make() -> KeyPair:
        return crypto.keypair_from_seed(next(counter).to_bytes(32, "big"))

    return make


@pytest.fixture
def registry():
    return OperatorRegistry()
