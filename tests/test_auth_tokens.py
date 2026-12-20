"""API-token policy and service: format, hashing, scopes, expiry, lifecycle.

The pure primitives run without a database; the service cases are
Postgres-backed like the rest of the suite and pin the security boundaries:
only the hash is stored, expired/revoked/unknown tokens never resolve,
``last_used_at`` is throttled, and one user never sees another's tokens.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select

from app.core.auth_tokens import (
    API_TOKEN_PREFIX,
    DEFAULT_TTL,
    MAX_TTL,
    bearer_token,
    generate_api_token,
    hash_api_token,
    is_bearer_scheme,
    is_csrf_never_exempt_path,
    is_editor_capability_path,
    is_token_forbidden_path,
    normalize_scopes,
    resolve_expiry,
    rotation_reminder,
    scope_allows,
)
from app.core.exceptions import InvalidOperationError
from app.models.auth import AuthToken, AuthUser
from app.repositories.auth import AuthTokenRepository, AuthUserRepository
from app.repositories.unit_of_work import UnitOfWork
from app.services.auth_tokens import AuthTokenService

ISSUER = "https://issuer.example.test"
T0 = datetime(2026, 12, 20, 12, 0, 0, tzinfo=UTC)


# ------------------------------------------------------------------ primitives


def test_generated_tokens_are_prefixed_unique_and_high_entropy() -> None:
    first = generate_api_token()
    second = generate_api_token()

    assert first.startswith(API_TOKEN_PREFIX)
    assert second.startswith(API_TOKEN_PREFIX)
    assert first != second
    # 32 urlsafe bytes -> at least 43 characters of payload.
    assert len(first) > len(API_TOKEN_PREFIX) + 40


def test_hashing_is_stable_hex_sha256_and_never_the_token() -> None:
    token = generate_api_token()
    digest = hash_api_token(token)

    assert digest == hash_api_token(token)
    assert len(digest) == 64
    assert all(char in "0123456789abcdef" for char in digest)
    assert token not in digest
    assert digest != hash_api_token(generate_api_token())


def test_bearer_parsing_is_scheme_case_insensitive_and_rejects_others() -> None:
    assert bearer_token("Bearer dos_abc") == "dos_abc"
    assert bearer_token("bearer   dos_abc  ") == "dos_abc"
    assert bearer_token("Basic abc") is None
    assert bearer_token("Bearer   ") is None
    assert bearer_token(None) is None
    assert is_bearer_scheme("Bearer dos_abc") is True
    assert is_bearer_scheme("Bearer") is True
    assert is_bearer_scheme("Basic abc") is False
    assert is_bearer_scheme(None) is False


def test_scope_normalization_defaults_and_write_implies_read() -> None:
    assert normalize_scopes(None) == ["read"]
    assert normalize_scopes([]) == ["read"]
    assert normalize_scopes(["read"]) == ["read"]
    assert normalize_scopes(["write"]) == ["write"]
    assert normalize_scopes(["write", "read", "read"]) == ["read", "write"]
    with pytest.raises(ValueError, match="unknown scope"):
        normalize_scopes(["admin"])
    with pytest.raises(ValueError, match="list of strings"):
        normalize_scopes("read")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="list of strings"):
        normalize_scopes([1])  # type: ignore[list-item]


def test_scope_enforcement_reads_for_safe_methods_writes_for_unsafe() -> None:
    assert scope_allows(["read"], "GET") is True
    assert scope_allows(["read"], "HEAD") is True
    assert scope_allows(["read"], "POST") is False
    assert scope_allows(["write"], "GET") is True
    assert scope_allows(["write"], "POST") is True
    assert scope_allows([], "GET") is False


def test_expiry_defaults_to_ninety_days_and_caps_at_one_year() -> None:
    assert resolve_expiry(None, now=T0) == T0 + DEFAULT_TTL
    assert resolve_expiry(T0 + timedelta(days=1), now=T0) == T0 + timedelta(days=1)
    assert resolve_expiry(T0 + MAX_TTL, now=T0) == T0 + MAX_TTL
    with pytest.raises(ValueError, match="timezone"):
        resolve_expiry(datetime(2026, 12, 21), now=T0)
    with pytest.raises(ValueError, match="future"):
        resolve_expiry(T0, now=T0)
    with pytest.raises(ValueError, match="future"):
        resolve_expiry(T0 - timedelta(days=1), now=T0)
    with pytest.raises(ValueError, match="365"):
        resolve_expiry(T0 + MAX_TTL + timedelta(seconds=1), now=T0)


def test_rotation_reminder_is_advisory() -> None:
    fresh = rotation_reminder(T0, T0 + timedelta(days=90), now=T0 + timedelta(days=1))
    assert fresh.rotation_due is False
    assert fresh.reasons == ()

    old = rotation_reminder(T0, T0 + timedelta(days=365), now=T0 + timedelta(days=91))
    assert old.rotation_due is True
    assert "age" in old.reasons

    expiring = rotation_reminder(T0, T0 + timedelta(days=20), now=T0 + timedelta(days=10))
    assert expiring.days_until_expiry == 10
    assert expiring.rotation_due is True
    assert "expiry" in expiring.reasons


@pytest.mark.parametrize(
    "path",
    [
        "/api/settings",
        "/api/settings/s3",
        "/api/setup/status",
        "/setup/status",
        "/api/auth/tokens",
        "/api/auth/tokens/abc",
        "/api/auth/oidc/login",
        "/api/auth/oidc/callback",
        "/api/auth/logout",
        # Fail-closed legacy auth tree: only the exact session probe is allowed.
        "/api/auth",
        "/api/auth/password",
        "/api/auth/session/extra",
        "/api/v1/auth/tokens",
        "/api/v1/settings",
    ],
)
def test_forbidden_paths(path: str) -> None:
    assert is_token_forbidden_path(path), path


@pytest.mark.parametrize(
    ("path", "editor"),
    [
        ("/api/episodes/0193f000-0000-7000-8000-000000000001/edit", True),
        ("/api/episodes/0193f000-0000-7000-8000-000000000001/edit/session", True),
        ("/api/episodes/0193f000-0000-7000-8000-000000000001/edit/project", True),
        ("/api/episodes/0193f000-0000-7000-8000-000000000001/edit/bundle/download", True),
        ("/api/episodes/0193f000-0000-7000-8000-000000000001/edit/media/master.mp4", True),
        ("/api/v1/episodes/0193f000-0000-7000-8000-000000000001/edit/session", True),
        # Ordinary episode routes are business routes, not the editor family.
        ("/api/episodes/0193f000-0000-7000-8000-000000000001", False),
        ("/api/episodes/0193f000-0000-7000-8000-000000000001/media/1", False),
        ("/api/episodes/0193f000-0000-7000-8000-000000000001/captions.srt", False),
        ("/api/episodes/0193f000-0000-7000-8000-000000000001/editor", False),
        ("/api/episodes/edit/session", False),
    ],
)
def test_editor_capability_family_is_precise(path: str, editor: bool) -> None:
    assert is_editor_capability_path(path) is editor, path
    if editor:
        assert is_token_forbidden_path(path), path


@pytest.mark.parametrize(
    "path",
    ["/api/shows", "/api/jobs/1", "/api/auth/session", "/api/episodes/x"],
)
def test_business_and_probe_paths_stay_token_callable(path: str) -> None:
    assert not is_token_forbidden_path(path), path


def test_csrf_never_exempt_paths() -> None:
    for path in (
        "/api/auth/oidc/login",
        "/api/auth/oidc/callback",
        "/api/auth/logout",
        "/api/setup/complete",
        "/setup/complete",
    ):
        assert is_csrf_never_exempt_path(path), path
    for path in ("/api/shows", "/api/auth/tokens"):
        assert not is_csrf_never_exempt_path(path), path


# ------------------------------------------------------------------ service


async def _user(uow: UnitOfWork, subject: str = "sub-1") -> AuthUser:
    return await uow.repo(AuthUserRepository).add(
        AuthUser(
            oidc_issuer=ISSUER,
            oidc_subject=subject,
            email=f"{subject}@example.test",
            name=subject,
            preferred_username=subject,
        )
    )


async def test_create_stores_only_the_hash_and_returns_plaintext_once(
    uow: UnitOfWork,
) -> None:
    user = await _user(uow)
    service = AuthTokenService(uow, clock=lambda: T0)

    created = await service.create(user_id=user.id, name="  Laptop  ", scopes=None, expires_at=None)

    assert created.token.startswith(API_TOKEN_PREFIX)
    assert created.view.name == "Laptop"
    assert created.view.scopes == ("read",)
    assert created.view.expires_at == T0 + DEFAULT_TTL
    assert created.view.revoked_at is None

    row = await uow.repo(AuthTokenRepository).get(created.view.id)
    assert row is not None
    assert row.token_hash == hash_api_token(created.token)
    assert row.token_hash != created.token
    stored = (await uow.session.scalars(select(AuthToken.token_hash))).all()
    assert created.token not in stored

    listed = await service.list_for_user(user.id)
    assert len(listed.items) == 1
    assert listed.total == 1
    assert listed.limit == 50
    assert listed.offset == 0
    assert not hasattr(listed.items[0], "token")


async def test_create_rejects_bad_names_and_expiries(uow: UnitOfWork) -> None:
    user = await _user(uow)
    service = AuthTokenService(uow, clock=lambda: T0)

    with pytest.raises(InvalidOperationError):
        await service.create(user_id=user.id, name="   ", scopes=None, expires_at=None)
    with pytest.raises(InvalidOperationError):
        await service.create(user_id=user.id, name="x" * 101, scopes=None, expires_at=None)
    with pytest.raises(InvalidOperationError, match="timezone"):
        await service.create(
            user_id=user.id,
            name="naive",
            scopes=None,
            expires_at=datetime(2026, 12, 21),
        )
    with pytest.raises(InvalidOperationError, match="365"):
        await service.create(
            user_id=user.id,
            name="too long",
            scopes=None,
            expires_at=T0 + MAX_TTL + timedelta(days=1),
        )
    with pytest.raises(InvalidOperationError, match="unknown scope"):
        await service.create(user_id=user.id, name="bad scope", scopes=["admin"], expires_at=None)


async def test_resolve_accepts_live_token_and_returns_owner_and_scopes(
    uow: UnitOfWork,
) -> None:
    user = await _user(uow)
    service = AuthTokenService(uow, clock=lambda: T0)
    created = await service.create(
        user_id=user.id, name="worker", scopes=["write"], expires_at=None
    )

    resolved = await service.resolve(created.token)

    assert resolved is not None
    assert resolved.token_id == created.view.id
    assert resolved.scopes == ("write",)
    assert resolved.user.id == user.id
    assert resolved.user.preferred_username == "sub-1"


async def test_resolve_rejects_unknown_expired_and_revoked_uniformly(
    uow: UnitOfWork,
) -> None:
    user = await _user(uow)
    now = [T0]
    service = AuthTokenService(uow, clock=lambda: now[0])
    created = await service.create(
        user_id=user.id,
        name="short",
        scopes=["read"],
        expires_at=T0 + timedelta(hours=1),
    )

    assert await service.resolve("dos_not-a-real-token") is None

    now[0] = T0 + timedelta(hours=2)
    assert await service.resolve(created.token) is None

    now[0] = T0
    later = await service.create(user_id=user.id, name="revoked", scopes=["read"], expires_at=None)
    assert await service.revoke(user_id=user.id, token_id=later.view.id) is True
    assert await service.resolve(later.token) is None


async def test_last_used_at_is_throttled_and_failures_never_fail_resolution(
    uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch
) -> None:
    user = await _user(uow)
    now = [T0]
    service = AuthTokenService(uow, clock=lambda: now[0])
    created = await service.create(
        user_id=user.id, name="throttle", scopes=["read"], expires_at=None
    )
    repo = uow.repo(AuthTokenRepository)

    assert (await repo.get(created.view.id)) is not None
    assert (await service.resolve(created.token)) is not None
    assert (await repo.get(created.view.id)).last_used_at == T0  # type: ignore[union-attr]

    now[0] = T0 + timedelta(seconds=30)
    assert (await service.resolve(created.token)) is not None
    assert (await repo.get(created.view.id)).last_used_at == T0  # type: ignore[union-attr]

    now[0] = T0 + timedelta(minutes=2)
    assert (await service.resolve(created.token)) is not None
    assert (await repo.get(created.view.id)).last_used_at == now[0]  # type: ignore[union-attr]

    async def boom(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("touch failed")

    monkeypatch.setattr(AuthTokenRepository, "touch_last_used", boom)
    now[0] = T0 + timedelta(minutes=10)
    assert (await service.resolve(created.token)) is not None


async def test_list_for_user_paginates_with_total(uow: UnitOfWork) -> None:
    user = await _user(uow)
    service = AuthTokenService(uow, clock=lambda: T0)
    for index in range(3):
        await service.create(user_id=user.id, name=f"token-{index}", scopes=None, expires_at=None)

    first = await service.list_for_user(user.id, limit=2, offset=0)
    assert first.total == 3
    assert first.limit == 2
    assert first.offset == 0
    assert len(first.items) == 2

    second = await service.list_for_user(user.id, limit=2, offset=2)
    assert second.total == 3
    assert len(second.items) == 1
    assert {view.id for view in first.items}.isdisjoint({view.id for view in second.items})


async def test_one_user_never_lists_or_revokes_another_users_token(
    uow: UnitOfWork,
) -> None:
    alice = await _user(uow, "alice")
    bob = await _user(uow, "bob")
    service = AuthTokenService(uow, clock=lambda: T0)
    created = await service.create(
        user_id=alice.id, name="alice-token", scopes=["read"], expires_at=None
    )

    bob_page = await service.list_for_user(bob.id)
    assert bob_page.items == ()
    assert bob_page.total == 0
    assert await service.revoke(user_id=bob.id, token_id=created.view.id) is False
    assert await service.resolve(created.token) is not None
    assert await service.revoke(user_id=alice.id, token_id=created.view.id) is True
    # Revoking twice is idempotent for the owner.
    assert await service.revoke(user_id=alice.id, token_id=created.view.id) is True


async def test_deleting_the_user_cascades_to_tokens(uow: UnitOfWork) -> None:
    user = await _user(uow)
    created = await AuthTokenService(uow, clock=lambda: T0).create(
        user_id=user.id, name="cascade", scopes=["read"], expires_at=None
    )
    assert await uow.repo(AuthTokenRepository).get(created.view.id) is not None

    await uow.repo(AuthUserRepository).delete(user)

    assert await uow.repo(AuthTokenRepository).get(created.view.id) is None
