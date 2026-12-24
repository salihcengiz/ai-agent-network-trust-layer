import pytest

from atel.delegation import (
    LINK_SIZE,
    ChainError,
    chain_hash,
    encode_chain,
    in_scope,
    scope_mask,
    sign_link,
    verify_chain,
)


@pytest.fixture
def setup(crypto, keygen, registry):
    human, agent, sub = keygen(), keygen(), keygen()
    registry.register(human.public, "alice")
    root = sign_link(crypto, human, agent.public, scope=scope_mask([1, 2, 3]), budget=500, expiry=100)
    return human, agent, sub, root


def test_single_link_chain_is_valid(crypto, registry, setup):
    _, agent, _, root = setup
    assert verify_chain((root,), agent.public, 50, registry, crypto) is None


def test_two_link_chain_with_attenuation_is_valid(crypto, registry, setup):
    _, agent, sub, root = setup
    child = sign_link(crypto, agent, sub.public, scope=scope_mask([2]), budget=200, expiry=80)
    assert verify_chain((root, child), sub.public, 50, registry, crypto) is None


def test_expired_chain(crypto, registry, setup):
    _, agent, _, root = setup
    assert verify_chain((root,), agent.public, 101, registry, crypto) is ChainError.EXPIRED


def test_unregistered_root(crypto, keygen, registry):
    stranger, agent = keygen(), keygen()
    link = sign_link(crypto, stranger, agent.public, scope=1, budget=1, expiry=10)
    assert verify_chain((link,), agent.public, 0, registry, crypto) is ChainError.UNREGISTERED_ROOT


@pytest.mark.parametrize(
    "kwargs, error",
    [
        (dict(scope=scope_mask([2, 9]), budget=100, expiry=50), ChainError.SCOPE_ESCALATION),
        (dict(scope=scope_mask([2]), budget=900, expiry=50), ChainError.BUDGET_ESCALATION),
        (dict(scope=scope_mask([2]), budget=100, expiry=500), ChainError.EXPIRY_ESCALATION),
    ],
)
def test_child_cannot_exceed_parent(crypto, registry, setup, kwargs, error):
    _, agent, sub, root = setup
    child = sign_link(crypto, agent, sub.public, **kwargs)
    assert verify_chain((root, child), sub.public, 10, registry, crypto) is error


def test_broken_chain(crypto, keygen, registry, setup):
    _, _, sub, root = setup
    outsider = keygen()  # not the subject of the root link
    child = sign_link(crypto, outsider, sub.public, scope=scope_mask([2]), budget=1, expiry=10)
    assert verify_chain((root, child), sub.public, 0, registry, crypto) is ChainError.BROKEN_CHAIN


def test_chain_for_another_agent(crypto, keygen, registry, setup):
    _, _, _, root = setup
    assert verify_chain((root,), keygen().public, 0, registry, crypto) is ChainError.WRONG_AGENT


def test_forged_link_signature(crypto, keygen, registry, setup):
    """An attacker claims a registered human as root but cannot produce the human's signature."""
    human, _, _, _ = setup
    attacker, sybil = keygen(), keygen()
    forged = sign_link(crypto, attacker, sybil.public, scope=1, budget=1, expiry=10)
    forged = type(forged)(human.public, forged.subject, forged.scope, forged.budget, forged.expiry, forged.signature)
    assert verify_chain((forged,), sybil.public, 0, registry, crypto) is ChainError.BAD_LINK_SIGNATURE


def test_too_deep_and_empty(crypto, keygen, registry, setup):
    _, agent, _, root = setup
    keys = [agent] + [keygen() for _ in range(3)]
    chain = [root]
    for parent, child in zip(keys, keys[1:]):
        chain.append(sign_link(crypto, parent, child.public, scope=scope_mask([1]), budget=1, expiry=10))
    assert verify_chain(tuple(chain), keys[-1].public, 0, registry, crypto) is ChainError.TOO_DEEP
    assert verify_chain((), agent.public, 0, registry, crypto) is ChainError.EMPTY


def test_encoding_and_hash(setup):
    _, _, _, root = setup
    assert len(root.encode()) == LINK_SIZE == 148
    assert len(encode_chain((root,))) == 1 + LINK_SIZE
    assert len(chain_hash((root,))) == 32


def test_scope_helpers():
    mask = scope_mask([0, 5])
    assert in_scope(mask, 0) and in_scope(mask, 5) and not in_scope(mask, 1)
