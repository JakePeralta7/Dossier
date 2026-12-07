"""Export request models.

The episode label export takes no body. The show-scoped Pensieve handoff can
pin the model rows whose weights ship, and can suppress the copy for a
seed-only refresh.
"""

from __future__ import annotations

from uuid import UUID

from app.api.schemas.common import APIModel


class PensieveExportRequest(APIModel):
    """Optional body for ``POST /api/shows/{id}/export/pensieve``."""

    voice_model_id: UUID | None = None
    asd_model_id: UUID | None = None
    include_weights: bool = True


__all__ = ["PensieveExportRequest"]
