"""Shared argument schemas for tool registrations.

Keeping descriptions and constraints in one place means the MCP input schema
and the helper signatures cannot drift apart. Dossier identifiers are UUIDs;
cluster and camera keys are opaque server-issued strings.
"""

from __future__ import annotations

from typing import Annotated
from uuid import UUID

from pydantic import Field

ShowId = Annotated[UUID, Field(description="Show UUID.")]

SeasonId = Annotated[UUID, Field(description="Season UUID within a show.")]

EpisodeId = Annotated[UUID, Field(description="Episode UUID.")]

PersonId = Annotated[UUID, Field(description="Person UUID.")]

JobId = Annotated[UUID, Field(description="Background job UUID.")]

ResourceId = Annotated[UUID, Field(description="Show resource UUID.")]

TurnId = Annotated[UUID, Field(description="Speaker turn UUID.")]

RunId = Annotated[UUID, Field(description="Training run UUID.")]

SourceId = Annotated[UUID, Field(description="Episode source UUID.")]

TrackId = Annotated[UUID, Field(description="Face track UUID.")]

#: Opaque, server-issued identifiers: Dossier accepts them as unbounded text
#: and validates them itself, so the MCP only rejects the empty string.
ClusterKey = Annotated[
    str,
    Field(description="Opaque match/face cluster key as returned by Dossier.", min_length=1),
]

CameraKey = Annotated[
    str,
    Field(description="Camera key for a seat position.", min_length=1),
]

Limit = Annotated[
    int,
    Field(
        description=(
            "Maximum rows to return (default 50). Values above DOSSIER_MAX_ROWS "
            "are clamped to that cap."
        ),
        ge=1,
    ),
]

Offset = Annotated[
    int,
    Field(description="Zero-based row offset (default 0).", ge=0),
]

Confirm = Annotated[
    bool,
    Field(
        description=("Must be true to perform this destructive or hard-to-reverse operation."),
    ),
]

__all__ = [
    "CameraKey",
    "ClusterKey",
    "Confirm",
    "EpisodeId",
    "JobId",
    "Limit",
    "Offset",
    "PersonId",
    "ResourceId",
    "RunId",
    "SeasonId",
    "ShowId",
    "SourceId",
    "TrackId",
    "TurnId",
]
