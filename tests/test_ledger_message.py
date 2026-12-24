import dataclasses

from atel.delegation import scope_mask, sign_link
from atel.ledger import PAYMENT_SIZE, Ledger, LedgerError, account_id, sign_payment, verify_payment
from atel.message import BASE_SIZE, AtelMessage, header_size, payload_digest, sign_message

OPERATOR = account_id("operator")


def test_payment_authorization_signature(crypto, keygen):
    agent, other = keygen(), keygen()
    auth = sign_payment(crypto, agent, OPERATOR, 1000, nonce=1)
    assert len(auth.encode()) == PAYMENT_SIZE == 96
    assert verify_payment(crypto, agent.public, auth)
    assert not verify_payment(crypto, other.public, auth)  # cannot be reused by another payer
    tampered = dataclasses.replace(auth, amount=1)
    assert not verify_payment(crypto, agent.public, tampered)


def test_reserve_settle_release():
    ledger, wallet, agent = Ledger(), b"w" * 32, b"a" * 32
    ledger.mint(wallet, 2500)
    assert ledger.reserve(wallet, agent, 1, 1000) is None
    assert ledger.reserve(wallet, agent, 2, 1000) is None
    assert ledger.reserve(wallet, agent, 3, 1000) is LedgerError.INSUFFICIENT_FUNDS
    ledger.settle(wallet, agent, OPERATOR, 1000, 1, tick=5)
    ledger.release(wallet, 1000)  # nonce 2 was not served
    assert ledger.balance(wallet) == 1500
    assert ledger.available(wallet) == 1500
    assert ledger.balance(OPERATOR) == 1000
    assert ledger.total_settled == 1000


def test_nonce_cannot_be_reused():
    ledger, wallet, agent = Ledger(), b"w" * 32, b"a" * 32
    ledger.mint(wallet, 10_000)
    assert ledger.reserve(wallet, agent, 7, 1000) is None
    ledger.release(wallet, 1000)
    assert ledger.reserve(wallet, agent, 7, 1000) is LedgerError.NONCE_REUSED


def test_blocks_form_a_verifiable_hash_chain():
    ledger, wallet, agent = Ledger(), b"w" * 32, b"a" * 32
    ledger.mint(wallet, 10_000)
    for nonce in range(1, 4):
        ledger.reserve(wallet, agent, nonce, 1000)
        ledger.settle(wallet, agent, OPERATOR, 1000, nonce, tick=nonce)
        ledger.seal_block(tick=nonce)
    assert ledger.seal_block(tick=9) is None  # nothing pending
    assert len(ledger.blocks) == 4  # genesis + 3
    assert ledger.blocks[2].prev_hash == ledger.blocks[1].hash
    assert ledger.verify_chain()
    ledger.blocks[1] = dataclasses.replace(ledger.blocks[1], n_tx=5)
    assert not ledger.verify_chain()


def test_header_sizes(crypto, keygen):
    human, agent = keygen(), keygen()
    link = sign_link(crypto, human, agent.public, scope=scope_mask([1]), budget=10, expiry=10)
    msg = AtelMessage(agent.public, 1, 0, 1, payload_digest(agent.public, 1, 1), chain=(link,))
    sign_message(crypto, agent, msg)
    assert len(msg.encode()) == msg.wire_size() == header_size(chain_links=1) == BASE_SIZE + 1 + 148
    msg2 = AtelMessage(agent.public, 2, 0, 1, payload_digest(agent.public, 2, 1), chain_ref=b"r" * 32)
    msg2.payment = sign_payment(crypto, agent, OPERATOR, 1000, 1)
    sign_message(crypto, agent, msg2)
    assert len(msg2.encode()) == msg2.wire_size() == BASE_SIZE + 32 + PAYMENT_SIZE
    assert crypto.verify(agent.public, msg2.signing_bytes(), msg2.signature)
