"""Editor capability tokens: HMAC, expiry, episode binding and the secret."""

from __future__ import annotations

import base64
import hmac
import re
from datetime import UTC, datetime, timedelta

import pytest

from app.config import settings
from app.core.exceptions import UnauthorizedError
from app.core.ids import new_uuid7
from app.edit.token import MAX_TOKEN_CHARS, mint, verify
from tests.settings_support import apply_settings

NOW = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)
TOKEN_CHARS = re.compile(r"[A-Za-z0-9_-]+")


def tamper(token: str, index: int) -> str:
    """Flip one decoded byte, so the MAC really changes (padding bits do not)."""
    raw = bytearray(base64.urlsafe_b64decode(token + "=" * (-len(token) % 4)))
    raw[index] ^= 0x01
    return base64.urlsafe_b64encode(bytes(raw)).rstrip(b"=").decode("ascii")


def test_minted_token_names_the_episode_and_expiry() -> None:
    episode = new_uuid7()
    minted = mint(episode, ttl_s=600, now=NOW)

    assert minted.episode_id == episode
    assert minted.expires_at == NOW + timedelta(seconds=600)
    assert len(minted.nonce) == 16
    assert TOKEN_CHARS.fullmatch(minted.value)
    # Unpadded base64url: nothing to escape in a query string, no separators.
    assert "=" not in minted.value
    assert "/" not in minted.value and "\\" not in minted.value

    verified = verify(minted.value, episode_id=episode, now=NOW + timedelta(seconds=599))
    assert verified.episode_id == episode
    assert verified.expires_at == minted.expires_at
    assert verified.nonce == minted.nonce
    assert verified.value == minted.value


def test_the_default_ttl_comes_from_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    apply_settings(monkeypatch, editor_token_ttl_s=1234)
    minted = mint(new_uuid7(), now=NOW)
    assert minted.expires_at == NOW + timedelta(seconds=1234)


def test_each_mint_has_a_fresh_nonce() -> None:
    episode = new_uuid7()
    first = mint(episode, now=NOW)
    second = mint(episode, now=NOW)
    assert first.nonce != second.nonce
    assert first.value != second.value


def test_a_tampered_payload_is_rejected() -> None:
    episode = new_uuid7()
    minted = mint(episode, now=NOW)
    with pytest.raises(UnauthorizedError):
        verify(tamper(minted.value, 0), episode_id=episode, now=NOW)


def test_a_tampered_mac_is_rejected() -> None:
    episode = new_uuid7()
    minted = mint(episode, now=NOW)
    with pytest.raises(UnauthorizedError):
        verify(tamper(minted.value, -1), episode_id=episode, now=NOW)


def test_an_expired_token_is_rejected_at_the_boundary() -> None:
    episode = new_uuid7()
    minted = mint(episode, ttl_s=60, now=NOW)
    assert verify(minted.value, episode_id=episode, now=minted.expires_at - timedelta(seconds=1))
    with pytest.raises(UnauthorizedError):
        verify(minted.value, episode_id=episode, now=minted.expires_at)


def test_a_token_for_another_episode_is_rejected() -> None:
    minted = mint(new_uuid7(), now=NOW)
    with pytest.raises(UnauthorizedError):
        verify(minted.value, episode_id=new_uuid7(), now=NOW)


def test_verification_always_reaches_the_constant_time_compare(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A prefix mismatch must not short-circuit before the MAC comparison."""

    episode = new_uuid7()
    minted = mint(episode, now=NOW)
    flipped = ("A" if minted.value[0] != "A" else "B") + minted.value[1:]
    real = hmac.compare_digest
    calls: list[tuple[object, object]] = []

    def spy(left: object, right: object) -> bool:
        calls.append((left, right))
        return real(left, right)

    monkeypatch.setattr("app.edit.token.hmac.compare_digest", spy)

    with pytest.raises(UnauthorizedError):
        verify(flipped, episode_id=episode, now=NOW)
    assert len(calls) == 1
    left, right = calls[0]
    assert isinstance(left, bytes) and isinstance(right, bytes)
    assert len(left) == len(right)

    # And the valid token still verifies with the same spy.
    calls.clear()
    assert verify(minted.value, episode_id=episode, now=NOW)
    assert len(calls) == 1


@pytest.mark.parametrize(
    "token",
    [
        "",
        "abc",
        "!!!!",
        "with space",
        "\u00e9\u00e9\u00e9\u00e9",
        "A" * (MAX_TOKEN_CHARS + 1),
        "A" * 44,  # decodes to exactly the MAC length: no payload
        "dGVzdA==",  # padded
    ],
)
def test_malformed_tokens_are_the_same_unauthorized_error(token: str) -> None:
    with pytest.raises(UnauthorizedError):
        verify(token, episode_id=new_uuid7(), now=NOW)


def test_a_configured_secret_signs_and_rotates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "editor_token_secret", "unit-secret")
    episode = new_uuid7()
    minted = mint(episode, now=NOW)
    assert "unit-secret" not in minted.value
    assert verify(minted.value, episode_id=episode, now=NOW)

    monkeypatch.setattr(settings, "editor_token_secret", "rotated-secret")
    with pytest.raises(UnauthorizedError):
        verify(minted.value, episode_id=episode, now=NOW)
    rotated = mint(episode, now=NOW)
    assert verify(rotated.value, episode_id=episode, now=NOW)


def test_the_generated_fallback_secret_is_stable_within_the_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "editor_token_secret", None)
    episode = new_uuid7()
    first = mint(episode, now=NOW)
    second = mint(episode, now=NOW)
    assert verify(first.value, episode_id=episode, now=NOW)
    assert verify(second.value, episode_id=episode, now=NOW)


def test_an_explicit_secret_does_not_accept_fallback_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "editor_token_secret", None)
    episode = new_uuid7()
    fallback = mint(episode, now=NOW)
    monkeypatch.setattr(settings, "editor_token_secret", "explicit-secret")
    with pytest.raises(UnauthorizedError):
        verify(fallback.value, episode_id=episode, now=NOW)
