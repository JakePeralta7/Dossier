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

import math
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from app.config import settings
from app.core.exceptions import InvalidOperationError
from app.core.ids import new_uuid7
from app.embed.face import FACE_EMBED_OUTPUT_DIMENSIONS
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



@dataclass(frozen=True, slots=True)
class AutoAssignThresholds:
    """Face auto-assign gate resolved from the face model's metrics.

    ``floor``/``margin`` are cosine similarities for the cluster-centroid
    score and its runner-up margin. They live under the ``face_floor`` /
    ``face_margin`` keys of ``metrics["thresholds"]`` (the brief's names),
    deliberately separate from ``match_floor`` / ``match_margin``: writing
    the auto-assign bar into the match keys would also move the face
    clustering bars that read them, which is a different distribution.
    Without fitted keys this resolver REFUSES: auto-assign may only run
    at a bar somebody fitted, never at the settings fallback the
    advisory suggestions use. ``enabled`` is a per-model opt-in:
    assignment runs only when ``metrics["thresholds"]
    ["auto_assign_enabled"]`` is explicitly JSON true; absence (or any
    non-boolean value) is suggest-only. Golden-set precision measured
    below the bar for unsupervised flips, so the default stays off.
    """

    floor: float
    margin: float
    enabled: bool
    source: str


def _threshold_number(raw: object) -> float | None:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    value = float(raw)
    return value if math.isfinite(value) else None


async def resolve_auto_assign_thresholds(
    uow: UnitOfWork, face_model_id: UUID | None
) -> AutoAssignThresholds:
    model = await _model_for_kind(uow, "face", face_model_id)
    raw = model.metrics.get("thresholds") if model is not None else None
    enabled = False
    floor: float | None = None
    margin: float | None = None
    source = ""
    if isinstance(raw, dict):
        flag = raw.get("auto_assign_enabled")
        enabled = flag if isinstance(flag, bool) else False
        face_floor = _threshold_number(raw.get("face_floor"))
        face_margin = _threshold_number(raw.get("face_margin"))
        if face_floor is not None and face_margin is not None:
            assert model is not None
            floor, margin = face_floor, face_margin
            source = f"{_model_source(model)} face_floor/face_margin"
    if floor is None or margin is None:
        raise InvalidOperationError(
            "face auto-assign is not fitted: no face_floor/face_margin on "
            "record; run the auto-assign fit first"
        )
    return AutoAssignThresholds(floor=floor, margin=margin, enabled=enabled, source=source)


async def record_auto_assign_calibration(
    uow: UnitOfWork,
    *,
    floor: float,
    margin: float,
    enabled: bool | None = None,
    calibration: dict[str, Any] | None = None,
) -> Model:
    """Store fitted auto-assign thresholds on the newest face model.

    Creates the face model row when none exists (the faceprints created by
    confirming clusters predate any model registration): kind ``face``,
    named for the configured embed backend, version ``auto-calibration``.
    Existing threshold keys (for example a calibrated ``match_floor``) are
    preserved; only ``face_floor`` / ``face_margin`` /
    ``auto_assign_enabled`` / ``calibration`` are written. ``enabled=None``
    preserves an existing flag (defaulting false when the row/flag is
    newly created: auto-assign is opt-in only), so a refit can never
    silently re-enable what an operator disabled; callers pass an
    explicit bool only to disable (non-separable fit) or enable
    deliberately. The caller owns the transaction.
    """
    models = uow.repo(ModelRepository)
    candidates = await models.list_by_kind("face")
    if enabled is None:
        existing_flag: object = None
        if candidates:
            current_raw = candidates[0].metrics.get("thresholds")
            if isinstance(current_raw, dict):
                existing_flag = current_raw.get("auto_assign_enabled")
        enabled = existing_flag if isinstance(existing_flag, bool) else False
    thresholds_extra: dict[str, Any] = {
        "face_floor": float(floor),
        "face_margin": float(margin),
        "auto_assign_enabled": bool(enabled),
        "calibration": dict(calibration or {}),
    }
    if candidates:
        model = candidates[0]
        current = model.metrics.get("thresholds")
        merged: dict[str, Any] = dict(current) if isinstance(current, dict) else {}
        merged.update(thresholds_extra)
        model.metrics = {**dict(model.metrics), "thresholds": merged}
        await uow.session.flush()
        return model
    backend = settings.face_embed_backend or "sface"
    path = settings.face_embed_model_path
    model = await models.add(
        Model(
            id=new_uuid7(),
            kind="face",
            name=backend,
            version="auto-calibration",
            path=str(path) if path is not None else "",
            dim=FACE_EMBED_OUTPUT_DIMENSIONS.get(backend),
            normalized=True,
            metrics={"thresholds": thresholds_extra},
        )
    )
    return model


__all__ = [
    "AutoAssignThresholds",
    "record_auto_assign_calibration",
    "resolve_auto_assign_thresholds",
    "resolve_face_thresholds",
    "resolve_match_thresholds",
]
