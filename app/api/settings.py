"""Settings API: GET/PUT ``/api/settings`` and draft S3 connection test.

Thin transport layer over :mod:`app.services.settings`. Reads and writes are
protected by the same host/setup/auth middleware as every other ``/api`` route:
the pre-setup gate blocks until setup is complete, optional OIDC requires a
session, and mutating requests require the session-bound CSRF header when auth
is enabled. Default-off LAN mode stays unauthenticated like the rest of the
app (DD1).

Secret values never appear in responses, errors or logs: responses expose only
``*_configured`` booleans and coded decryption errors.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Header, Request, Response
from fastapi.responses import JSONResponse

from app.api.deps import UoWDep
from app.api.errors import problem_response
from app.api.schemas.errors import errors
from app.api.schemas.settings import (
    BootstrapFactOut,
    SettingFieldOut,
    SettingGroupOut,
    SettingSectionOut,
    SettingsOut,
    SettingsS3TestRequest,
    SettingsUpdateOut,
    SettingsUpdateRequest,
)
from app.api.schemas.setup import S3ConnectionTestOut
from app.config import PERSISTED_ALL_FIELDS
from app.core.exceptions import PreconditionRequiredError
from app.core.settings_errors import (
    SettingsConflictError,
    SettingsKeyInvalidError,
    SettingsKeyMissingError,
    SettingsSecretUnavailableError,
    SettingsStoreError,
    SettingsValidationError,
)
from app.core.settings_registry import SETTINGS_SECTIONS, parse_etag_revision
from app.services.settings import (
    BootstrapFact,
    SettingsService,
    SettingsUpdateResult,
    SettingsView,
)

router = APIRouter(tags=["settings"])


def _normalized_fields(fields: dict[str, str]) -> dict[str, str]:
    """Collapse nested list-item locations onto their top-level setting key."""

    normalized: dict[str, str] = {}
    for raw_key, message in fields.items():
        top = raw_key.split(".", 1)[0]
        key = top if top in PERSISTED_ALL_FIELDS else raw_key
        normalized.setdefault(key, message)
    return normalized


def _settings_error_response(request: Request, exc: SettingsStoreError) -> JSONResponse:
    """Map coded settings-store errors onto the canonical ErrorOut envelope."""

    if isinstance(exc, SettingsConflictError):
        return problem_response(
            request,
            status=409,
            code=exc.code,
            detail="settings revision conflict",
        )
    if isinstance(exc, SettingsValidationError):
        return problem_response(
            request,
            status=422,
            code="ValidationError",
            detail="settings validation failed",
            fields=_normalized_fields(exc.fields),
        )
    if isinstance(exc, (SettingsKeyMissingError, SettingsKeyInvalidError)):
        return problem_response(
            request,
            status=503,
            code=exc.code,
            detail="settings encryption key is not configured",
        )
    if isinstance(exc, SettingsSecretUnavailableError):
        return problem_response(
            request,
            status=503,
            code=exc.code,
            detail="stored secret cannot be decrypted",
        )
    detail = (
        "stored secret cannot be decrypted"
        if exc.code
        in {"settings_secret_unreadable", "settings_key_missing", "settings_key_invalid"}
        else "settings store is unavailable"
    )
    return problem_response(request, status=503, code=exc.code, detail=detail)


def _actor(request: Request) -> str:
    """Audit actor: authenticated OIDC user when present, else local admin."""

    resolved = getattr(request.state, "auth_session", None)
    if resolved is not None:
        user = resolved.user
        for attribute in ("preferred_username", "email", "name"):
            value = getattr(user, attribute, None)
            if isinstance(value, str) and value.strip():
                return value.strip()
        user_id = getattr(user, "id", None)
        if user_id is not None:
            return f"user:{user_id}"
    return "local"


def _resolve_expected_revision(if_match: str | None, body_revision: int | None) -> int:
    header_revision: int | None = None
    if if_match is not None:
        try:
            header_revision = parse_etag_revision(if_match)
        except ValueError:
            raise SettingsValidationError(
                {"If-Match": "must be a valid settings revision ETag"}
            ) from None
    if (
        header_revision is not None
        and body_revision is not None
        and header_revision != body_revision
    ):
        raise SettingsValidationError({"revision": "does not match If-Match"})
    expected = header_revision if header_revision is not None else body_revision
    if expected is None:
        raise PreconditionRequiredError(
            "expected settings revision is required (If-Match header or body revision)"
        )
    return expected


def _build_bootstrap_out(
    facts: tuple[BootstrapFact, ...],
) -> list[BootstrapFactOut]:
    return [
        BootstrapFactOut(
            key=fact.key,
            label=fact.label,
            value=fact.value,
            configured=fact.configured,
        )
        for fact in facts
    ]


def _build_settings_out(view: SettingsView, facts: tuple[BootstrapFact, ...] = ()) -> SettingsOut:
    sections: list[SettingSectionOut] = []
    for section in SETTINGS_SECTIONS:
        groups: list[SettingGroupOut] = []
        for group in section.groups:
            fields: list[SettingFieldOut] = []
            for field in group.fields:
                fields.append(
                    SettingFieldOut(
                        key=field.key,
                        label=field.label,
                        description=field.description,
                        type=field.type,
                        options=list(field.options) if field.options is not None else None,
                        min=field.min,
                        max=field.max,
                        secret=field.secret,
                        restart_required=field.restart_required,
                        restart_processes=list(field.restart_processes),
                        configured=(
                            bool(view.secret_configured.get(field.key, False))
                            if field.secret
                            else None
                        ),
                    )
                )
            groups.append(
                SettingGroupOut(
                    id=group.id,
                    label=group.label,
                    description=group.description,
                    fields=fields,
                )
            )
        sections.append(
            SettingSectionOut(
                id=section.id,
                label=section.label,
                description=section.description,
                groups=groups,
            )
        )
    return SettingsOut(
        revision=view.revision,
        etag=view.etag,
        updated_at=view.updated_at,
        updated_by=view.updated_by,
        sections=sections,
        values=dict(view.values),
        bootstrap=_build_bootstrap_out(facts),
        s3_access_key_configured=bool(view.secret_configured.get("s3_access_key", False)),
        s3_secret_key_configured=bool(view.secret_configured.get("s3_secret_key", False)),
        oidc_client_secret_configured=bool(view.secret_configured.get("oidc_client_secret", False)),
        secret_errors=dict(view.secret_errors),
    )


def _build_update_out(
    result: SettingsUpdateResult, facts: tuple[BootstrapFact, ...] = ()
) -> SettingsUpdateOut:
    base = _build_settings_out(result.view, facts)
    return SettingsUpdateOut(
        **base.model_dump(),
        restart_required=list(result.restart_required),
    )


@router.get(
    "/api/settings",
    response_model=SettingsOut,
    responses={**errors(503)},
)
async def get_settings(
    request: Request,
    response: Response,
    uow: UoWDep,
) -> SettingsOut | JSONResponse:
    """Return grouped metadata, non-secret values, revision and ETag."""

    try:
        service = SettingsService(uow)
        view = await service.get_view()
        facts = service.bootstrap_facts()
    except SettingsStoreError as exc:
        return _settings_error_response(request, exc)
    out = _build_settings_out(view, facts)
    response.headers["ETag"] = out.etag
    return out


@router.put(
    "/api/settings",
    response_model=SettingsUpdateOut,
    responses={**errors(409, 422, 428, 503)},
)
async def update_settings(
    payload: SettingsUpdateRequest,
    request: Request,
    response: Response,
    uow: UoWDep,
    if_match: Annotated[str | None, Header(alias="If-Match")] = None,
) -> SettingsUpdateOut | JSONResponse:
    """Atomically update persisted settings with optimistic concurrency."""

    try:
        expected = _resolve_expected_revision(if_match, payload.revision)
        service = SettingsService(uow)
        result = await service.update(
            expected_revision=expected,
            raw_values=payload.values,
            actor=_actor(request),
        )
        facts = service.bootstrap_facts()
    except SettingsStoreError as exc:
        return _settings_error_response(request, exc)
    out = _build_update_out(result, facts)
    response.headers["ETag"] = out.etag
    response.headers["Cache-Control"] = "no-store"
    return out


@router.post(
    "/api/settings/test-s3",
    response_model=S3ConnectionTestOut,
    responses={**errors(422, 503)},
)
async def test_s3_settings(
    request: Request,
    payload: SettingsS3TestRequest,
    uow: UoWDep,
) -> S3ConnectionTestOut | JSONResponse:
    """Probe draft S3 values merged with stored secrets; never persists."""

    try:
        result = await SettingsService(uow).test_s3_draft(
            endpoint_url=payload.s3_endpoint_url,
            bucket=payload.s3_bucket,
            region=payload.s3_region,
            addressing_style=payload.s3_addressing_style,
            access_key=payload.s3_access_key,
            secret_key=payload.s3_secret_key,
        )
    except SettingsStoreError as exc:
        return _settings_error_response(request, exc)
    return S3ConnectionTestOut.model_validate(result)


__all__ = ["router"]
