"""Shared match-threshold resolution.

``match_floor`` and ``match_margin`` gate cosine *similarity* scores: higher is
better, and a cosine distance must never be compared to them. The M7 train
worker stores calibrated values on the voice model's ``metrics["thresholds"]``;
without a calibrated model the application settings are the fallback. Identity
suggestions and the Pensieve handoff resolve their gates here so the two can
never drift apart.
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

    models = uow.repo(ModelRepository)
    model: Model | None
    if voice_model_id is not None:
        model = await uow.repository(Model).require(voice_model_id)
        if model.kind != "voice":
            raise InvalidOperationError(
                f"model {voice_model_id} is {model.kind!r}, not a voice model"
            )
    else:
        candidates = await models.list_by_kind("voice")
        model = candidates[0] if candidates else None

    measured = _measured_thresholds(model)
    if model is not None and measured is not None:
        floor, margin = measured
        source = (
            f'model {model.name!r} version {model.version!r} '
            '(metrics["thresholds"])'
        )
        return floor, margin, source
    return (
        float(settings.match_floor),
        float(settings.match_margin),
        "settings (no calibrated voice model thresholds on record)",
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


__all__ = ["resolve_match_thresholds"]
