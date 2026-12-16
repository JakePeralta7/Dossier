"""Postgres-backed auth persistence: user upsert, sessions, expiry and cascade."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import func, select

from app.core.auth import (
    SESSION_IDLE_SECONDS,
    SESSION_MAX_SECONDS,
    hash_session_token,
)
from app.models.auth import AuthSession, AuthUser
from app.repositories.auth import AuthSessionRepository, AuthUserRepository
from app.repositories.unit_of_work import UnitOfWork
from app.services.auth import AuthService

ISSUER = "https://issuer.example.test"
T0 = datetime(2026, 12, 16, 12, 0, 0, tzinfo=UTC)
PROFILE = {
    "email": "alice@example.test",
    "name": "Alice Example",
    "preferred_username": "alice",
}


def _service(uow: UnitOfWork, now: list[datetime]) -> AuthService:
    return AuthService(uow, clock=lambda: now[0])


async def _session_row(uow: UnitOfWork, raw_token: str) -> AuthSession:
    record = await uow.repo(AuthSessionRepository).get(hash_session_token(raw_token))
    assert record is not None
    return record


async def test_login_creates_user_and_session_then_profile_updates_same_user(
    uow: UnitOfWork,
) -> None:
    now = [T0]
    service = _service(uow, now)

    first = await service.login_complete(ISSUER, "sub-1", PROFILE)

    assert first.user.email == "alice@example.test"
    assert first.user.name == "Alice Example"
    assert first.user.preferred_username == "alice"
    assert first.expires_at == T0 + timedelta(seconds=SESSION_IDLE_SECONDS)
    assert first.session_token != first.csrf_token

    users = uow.repo(AuthUserRepository)
    user = await users.find_by_identity(ISSUER, "sub-1")
    assert user is not None
    assert user.id == first.user.id

    row = await _session_row(uow, first.session_token)
    assert row.user_id == user.id
    assert row.csrf_token == first.csrf_token
    assert row.last_seen_at == T0
    assert row.expires_at == T0 + timedelta(seconds=SESSION_IDLE_SECONDS)
    assert (await uow.repo(AuthSessionRepository).get_with_user(row.token_hash)) is not None

    updated_profile = {
        "email": "alice.new@example.test",
        "name": "Alice Updated",
        "preferred_username": "alice2",
    }
    now[0] = T0 + timedelta(minutes=5)
    second = await service.login_complete(ISSUER, "sub-1", updated_profile)

    assert second.user.id == first.user.id
    assert second.user.email == "alice.new@example.test"
    assert second.user.name == "Alice Updated"
    assert second.user.preferred_username == "alice2"
    assert second.session_token != first.session_token
    assert await users.count() == 1
    assert await uow.repo(AuthSessionRepository).count() == 2
    refreshed = await users.require_by_identity(ISSUER, "sub-1")
    assert refreshed.email == "alice.new@example.test"
    assert refreshed.name == "Alice Updated"
    assert refreshed.preferred_username == "alice2"


async def test_login_unique_violation_race_rereads_and_updates_winner(
    uow: UnitOfWork,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [T0]
    service = _service(uow, now)
    first = await service.login_complete(ISSUER, "sub-race", PROFILE)

    original = AuthUserRepository.find_by_identity
    calls = 0

    async def flaky_lookup(self: AuthUserRepository, issuer: str, subject: str) -> AuthUser | None:
        nonlocal calls
        calls += 1
        if calls == 1:
            # Simulate another login inserting the identity between our lookup
            # and our insert; the subsequent INSERT raises a real unique
            # violation on the (oidc_issuer, oidc_subject) constraint.
            return None
        return await original(self, issuer, subject)

    monkeypatch.setattr(AuthUserRepository, "find_by_identity", flaky_lookup)

    now[0] = T0 + timedelta(minutes=1)
    raced = await service.login_complete(
        ISSUER,
        "sub-race",
        {
            "email": "winner@example.test",
            "name": "Winner Updated",
            "preferred_username": "winner",
        },
    )

    assert calls == 2
    assert raced.user.id == first.user.id
    assert raced.user.email == "winner@example.test"
    assert raced.user.name == "Winner Updated"
    assert raced.user.preferred_username == "winner"
    users = uow.repo(AuthUserRepository)
    assert await users.count() == 1
    stored = await users.require_by_identity(ISSUER, "sub-race")
    assert stored.email == "winner@example.test"
    assert await uow.repo(AuthSessionRepository).count() == 2


async def test_raw_session_token_is_never_stored(uow: UnitOfWork) -> None:
    now = [T0]
    result = await _service(uow, now).login_complete(ISSUER, "sub-hash", PROFILE)
    raw = result.session_token

    row = await _session_row(uow, raw)
    assert row.token_hash == hash_session_token(raw)
    assert row.token_hash != raw
    assert len(row.token_hash) == 64
    assert raw not in row.token_hash
    assert row.csrf_token == result.csrf_token
    assert raw not in row.csrf_token

    all_values = (
        row.token_hash,
        row.csrf_token,
        str(row.user_id),
        str(row.created_at),
        str(row.last_seen_at),
        str(row.expires_at),
    )
    assert all(raw not in value for value in all_values)

    fetched = (
        await uow.session.execute(
            select(AuthSession).where(AuthSession.token_hash == hash_session_token(raw))
        )
    ).scalar_one()
    assert fetched.token_hash == hash_session_token(raw)


async def test_resolve_session_returns_user_and_csrf_with_throttled_touch(
    uow: UnitOfWork,
) -> None:
    now = [T0]
    service = _service(uow, now)
    login = await service.login_complete(ISSUER, "sub-touch", PROFILE)

    resolved = await service.resolve_session(login.session_token)
    assert resolved is not None
    assert resolved.user.id == login.user.id
    assert resolved.user.email == PROFILE["email"]
    assert resolved.csrf_token == login.csrf_token
    assert resolved.last_seen_at == T0
    assert resolved.expires_at == T0 + timedelta(seconds=SESSION_IDLE_SECONDS)

    # 30s after creation is inside the 60s throttle: no touch write.
    now[0] = T0 + timedelta(seconds=30)
    resolved = await service.resolve_session(login.session_token)
    assert resolved is not None
    row = await _session_row(uow, login.session_token)
    await uow.session.refresh(row)
    assert row.last_seen_at == T0
    assert row.expires_at == T0 + timedelta(seconds=SESSION_IDLE_SECONDS)

    # Past 60s since the last touch: last_seen/expires advance, capped by max.
    now[0] = T0 + timedelta(seconds=61)
    resolved = await service.resolve_session(login.session_token)
    assert resolved is not None
    assert resolved.last_seen_at == now[0]
    assert resolved.expires_at == now[0] + timedelta(seconds=SESSION_IDLE_SECONDS)
    row = await _session_row(uow, login.session_token)
    await uow.session.refresh(row)
    assert row.last_seen_at == now[0]
    assert row.expires_at == now[0] + timedelta(seconds=SESSION_IDLE_SECONDS)

    # 30s after that touch: throttled again.
    now[0] = now[0] + timedelta(seconds=30)
    resolved = await service.resolve_session(login.session_token)
    assert resolved is not None
    assert resolved.last_seen_at == T0 + timedelta(seconds=61)


async def test_resolve_session_enforces_idle_expiry_without_extending(
    uow: UnitOfWork,
) -> None:
    now = [T0]
    service = _service(uow, now)
    login = await service.login_complete(ISSUER, "sub-idle", PROFILE)

    # One second before the idle deadline still resolves and slides forward.
    now[0] = T0 + timedelta(seconds=SESSION_IDLE_SECONDS - 1)
    assert await service.resolve_session(login.session_token) is not None

    # At the exact idle deadline the session is rejected and left untouched.
    now[0] = T0 + timedelta(seconds=2 * SESSION_IDLE_SECONDS)
    assert await service.resolve_session(login.session_token) is None
    row = await _session_row(uow, login.session_token)
    await uow.session.refresh(row)
    assert row.last_seen_at == T0 + timedelta(seconds=SESSION_IDLE_SECONDS - 1)
    assert row.expires_at == T0 + timedelta(seconds=SESSION_IDLE_SECONDS - 1) + timedelta(
        seconds=SESSION_IDLE_SECONDS
    )


async def test_resolve_session_enforces_absolute_max_expiry(uow: UnitOfWork) -> None:
    now = [T0]
    service = _service(uow, now)
    login = await service.login_complete(ISSUER, "sub-max", PROFILE)

    # Slide the idle window every 11h (under the 12h idle limit) until the
    # 7-day absolute cap clips expires_at to created_at + max.
    for hours in range(11, 166, 11):
        now[0] = T0 + timedelta(hours=hours)
        resolved = await service.resolve_session(login.session_token)
        assert resolved is not None

    row = await _session_row(uow, login.session_token)
    await uow.session.refresh(row)
    assert row.expires_at == T0 + timedelta(seconds=SESSION_MAX_SECONDS)
    last_seen_before = row.last_seen_at

    now[0] = T0 + timedelta(seconds=SESSION_MAX_SECONDS)
    assert await service.resolve_session(login.session_token) is None
    row = await _session_row(uow, login.session_token)
    await uow.session.refresh(row)
    assert row.last_seen_at == last_seen_before
    assert row.expires_at == T0 + timedelta(seconds=SESSION_MAX_SECONDS)


async def test_resolve_unknown_or_empty_token_is_none(uow: UnitOfWork) -> None:
    service = _service(uow, [T0])
    assert await service.resolve_session(None) is None
    assert await service.resolve_session("") is None
    assert await service.resolve_session("not-a-real-token") is None


async def test_logout_deletes_session_row(uow: UnitOfWork) -> None:
    now = [T0]
    service = _service(uow, now)
    login = await service.login_complete(ISSUER, "sub-logout", PROFILE)

    assert await service.logout(login.session_token) is True
    assert await service.resolve_session(login.session_token) is None
    assert await uow.repo(AuthSessionRepository).count() == 0
    assert await service.logout(login.session_token) is False
    assert await service.logout(None) is False


async def test_deleting_user_cascades_sessions(uow: UnitOfWork) -> None:
    now = [T0]
    service = _service(uow, now)
    login = await service.login_complete(ISSUER, "sub-cascade", PROFILE)
    users = uow.repo(AuthUserRepository)
    user = await users.require_by_identity(ISSUER, "sub-cascade")
    assert await uow.repo(AuthSessionRepository).count() == 1

    await users.delete(user)

    assert await uow.repo(AuthSessionRepository).count() == 0
    assert await service.resolve_session(login.session_token) is None


async def test_delete_expired_prunes_only_expired_sessions(uow: UnitOfWork) -> None:
    now = [T0]
    service = _service(uow, now)
    old = await service.login_complete(ISSUER, "sub-old", PROFILE)
    now[0] = T0 + timedelta(seconds=SESSION_MAX_SECONDS)
    fresh = await service.login_complete(ISSUER, "sub-fresh", PROFILE)

    sessions = uow.repo(AuthSessionRepository)
    removed = await sessions.delete_expired(now=now[0])
    assert removed == 1
    assert await sessions.get(hash_session_token(old.session_token)) is None
    assert await sessions.get(hash_session_token(fresh.session_token)) is not None
    count_stmt = select(func.count()).select_from(AuthSession)
    assert int((await uow.session.scalar(count_stmt)) or 0) == 1
