"""Edit project revision and editor session response models.

A revision row also carries its workspace-relative storage path. The API never
exposes it: this model declares only the metadata the editor needs, and every
download derives its path from ids inside the service.
"""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Literal, cast
from uuid import UUID

from app.api.schemas.common import APIModel
from app.models.edit_project import EditProjectRevision

if TYPE_CHECKING:
    from app.services.edit_sessions import EditSession

RevisionSource = Literal["worker", "web"]


class EditRevisionOut(APIModel):
    id: UUID
    revision: int
    source: RevisionSource
    base_revision: int | None
    schema_version: int
    sha256: str
    size_bytes: int
    created_at: datetime

    @classmethod
    def from_row(cls, row: EditProjectRevision) -> EditRevisionOut:
        return cls(
            id=row.id,
            revision=row.revision,
            # The database check constraint allows exactly the two values.
            source=cast(RevisionSource, row.source),
            base_revision=row.base_revision,
            schema_version=row.schema_version,
            sha256=row.sha256,
            size_bytes=row.size_bytes,
            created_at=row.created_at,
        )


class EditProjectLinkOut(APIModel):
    """Where the canonical project lives and the validator it currently has."""

    url: str
    etag: str


class EditMediaOut(APIModel):
    """One virtual media name; the URL never carries the token."""

    name: str
    url: str
    kind: str


class EditResourceOut(APIModel):
    """One active show resource under a virtual name."""

    name: str
    url: str
    kind: str
    id: UUID


class EditSessionOut(APIModel):
    """A capability session for the browser editor.

    ``token`` is the capability itself (send it as ``X-Dossier-Edit-Token`` or
    the ``token`` query parameter); it is not authentication and must not be
    logged. Every URL is episode-relative and names only virtual media.
    """

    token: str
    expires_at: datetime
    base_revision: int
    project: EditProjectLinkOut
    media: list[EditMediaOut]
    resources: list[EditResourceOut]

    @classmethod
    def from_session(cls, session: EditSession) -> EditSessionOut:
        base = f"/api/episodes/{session.episode_id}/edit"
        return cls(
            token=session.token,
            expires_at=session.expires_at,
            base_revision=session.base_revision,
            project=EditProjectLinkOut(
                url=f"{base}/project?browser=1", etag=session.project_etag
            ),
            media=[
                EditMediaOut(
                    name=entry.name,
                    url=f"{base}/media/{entry.name}",
                    kind=entry.kind,
                )
                for entry in session.media.values()
            ],
            resources=[
                EditResourceOut(
                    name=entry.name,
                    url=f"{base}/resources/{entry.name}",
                    kind=entry.kind,
                    id=entry.resource_id,
                )
                for entry in session.resources.values()
            ],
        )


class EditProxiesPreparingOut(APIModel):
    """The 409 body while the browser proxies are being encoded.

    Deliberately structured rather than the generic error envelope: the client
    needs the job id and how long to wait before retrying the session request.
    """

    code: Literal["ProxiesPreparing"] = "ProxiesPreparing"
    detail: str
    job_id: UUID
    retry_after_s: int


__all__ = [
    "EditMediaOut",
    "EditProjectLinkOut",
    "EditProxiesPreparingOut",
    "EditResourceOut",
    "EditRevisionOut",
    "EditSessionOut",
    "RevisionSource",
]
