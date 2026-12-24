from atel.identity import PUBLIC_KEY_SIZE, SIGNATURE_SIZE, make_crypto


def test_sign_verify_roundtrip(crypto, keygen):
    kp = keygen()
    sig = crypto.sign(kp, b"hello")
    assert len(kp.public) == PUBLIC_KEY_SIZE
    assert len(sig) == SIGNATURE_SIZE
    assert crypto.verify(kp.public, b"hello", sig)


def test_tampered_data_or_wrong_key_fails(crypto, keygen):
    kp, other = keygen(), keygen()
    sig = crypto.sign(kp, b"hello")
    assert not crypto.verify(kp.public, b"hellO", sig)
    assert not crypto.verify(other.public, b"hello", sig)
    assert not crypto.verify(kp.public, b"hello", bytes(64))


def test_keys_are_deterministic_per_seed(crypto):
    seed = bytes(range(32))
    assert crypto.keypair_from_seed(seed).public == crypto.keypair_from_seed(seed).public


def test_malformed_public_key_is_rejected(crypto, keygen):
    sig = crypto.sign(keygen(), b"x")
    assert not crypto.verify(b"short", b"x", sig)


def test_make_crypto_names():
    assert make_crypto("ed25519").name == "ed25519"
    assert make_crypto("fast").name == "fast-sim"


def test_registry(registry, keygen):
    human = keygen()
    assert not registry.is_registered(human.public)
    registry.register(human.public, "subscriber-1")
    assert registry.is_registered(human.public)
    assert registry.subscriber(human.public) == "subscriber-1"
    assert len(registry) == 1
