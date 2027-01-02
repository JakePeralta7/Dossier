"""Export request models.

The episode label export takes no body. The show-scoped roster export bundle
can pin the model rows whose weights ship, and can suppress the copy for a
seed-only refresh.
"""

from __future__ import annotations

from uuid import UUID

from app.api.schemas.common import APIModel


class RosterExportBundleRequest(APIModel):
    """Optional body for ``POST /api/shows/{id}/export/roster-bundle``."""

    voice_model_id: UUID | None = None
    asd_model_id: UUID | None = None
    include_weights: bool = True


__all__ = ["RosterExportBundleRequest"]
