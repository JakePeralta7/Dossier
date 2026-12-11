"""Shared match-threshold resolution.

``match_floor`` and ``match_margin`` gate cosine *similarity* scores: higher is
better, and a cosine distance must never be compared to them. The M7 train
worker stores calibrated values on the voice model's ``metrics["thresholds"]``;
without a calibrated model the application settings are the fallback. Identity
suggestions and the Pensieve handoff resolve their voice gates here so the two
can never drift apart. Face candidates resolve through the parallel face
resolver: a calibrated face model wins, then the face-specific settings
(each unset one inheriting its legacy counterpart as a temporary fallback).
"""

from __future__ import annotations

from uuid import UUID

from app.config import settings
from app.core.exceptions import InvalidOperationError
from app.models.model import Model
from app.repositories.model import ModelRepository
from app.repositories.unit_of_work import UnitOfWork


async def resolve_match_thresholds(
    uow: UnitOfWork, voice_model_id: UUID | None
) -> tuple[float, float, str]:
    """Measured thresholds from the voice model, else the app settings.

    The M7 train worker stores ``metrics["thresholds"]`` as
    ``{"match_floor": ..., "match_margin": ...}``. Both keys must be
    numbers for the model to win; a partial object falls back as a whole so
    the two gates always come from one calibration.
    """

    model = await _model_for_kind(uow, "voice", voice_model_id)
    measured = _measured_thresholds(model)
    if model is not None and measured is not None:
        floor, margin = measured
        return floor, margin, _model_source(model)
    return (
        float(settings.match_floor),
        float(settings.match_margin),
        "settings (no calibrated voice model thresholds on record)",
    )


async def resolve_face_thresholds(
    uow: UnitOfWork, face_model_id: UUID | None
) -> tuple[float, float, str]:
    """Measured thresholds from the face model, else the face settings.

    Mirrors :func:`resolve_match_thresholds`: a face model's
    ``metrics["thresholds"]`` wins only when both keys are numbers (a
    partial object falls back as a whole, so the gates always come from one
    calibration). Below the model, each unset face setting
    (``face_match_floor`` / ``face_match_margin``) inherits its legacy
    ``match_floor`` / ``match_margin`` counterpart; that legacy fallback is
    temporary until a calibrated face model is on record.
    """

    model = await _model_for_kind(uow, "face", face_model_id)
    measured = _measured_thresholds(model)
    if model is not None and measured is not None:
        floor, margin = measured
        return floor, margin, _model_source(model)

    face_floor = settings.face_match_floor
    face_margin = settings.face_match_margin
    floor = float(face_floor) if face_floor is not None else float(settings.match_floor)
    margin = (
        float(face_margin) if face_margin is not None else float(settings.match_margin)
    )
    if face_floor is None and face_margin is None:
        source = "settings (no calibrated face model thresholds on record)"
    elif face_floor is not None and face_margin is not None:
        source = (
            "settings (face_match_floor/face_match_margin; "
            "no calibrated face model thresholds on record)"
        )
    elif face_floor is not None:
        source = (
            "settings (face_match_floor + legacy match_margin; "
            "no calibrated face model thresholds on record)"
        )
    else:
        source = (
            "settings (legacy match_floor + face_match_margin; "
            "no calibrated face model thresholds on record)"
        )
    return floor, margin, source


async def _model_for_kind(
    uow: UnitOfWork, kind: str, model_id: UUID | None
) -> Model | None:
    """The requested model, else the newest registered model of ``kind``."""

    if model_id is not None:
        model = await uow.repository(Model).require(model_id)
        if model.kind != kind:
            raise InvalidOperationError(
                f"model {model_id} is {model.kind!r}, not a {kind} model"
            )
        return model
    candidates = await uow.repo(ModelRepository).list_by_kind(kind)
    return candidates[0] if candidates else None


def _model_source(model: Model) -> str:
    return (
        f'model {model.name!r} version {model.version!r} '
        '(metrics["thresholds"])'
    )


def _measured_thresholds(model: Model | None) -> tuple[float, float] | None:
    if model is None:
        return None
    raw = model.metrics.get("thresholds")
    if not isinstance(raw, dict):
        return None
    floor = raw.get("match_floor")
    margin = raw.get("match_margin")
    if isinstance(floor, bool) or isinstance(margin, bool):
        return None
    if not isinstance(floor, (int, float)) or not isinstance(margin, (int, float)):
        return None
    return float(floor), float(margin)


__all__ = ["resolve_face_thresholds", "resolve_match_thresholds"]
