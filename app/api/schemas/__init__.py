"""Schema package: one module per router plus shared transport types."""

from app.api.schemas.common import APIModel, Page
from app.api.schemas.edits import EditRevisionOut
from app.api.schemas.episodes import (
    EpisodeCreate,
    EpisodeDetailOut,
    EpisodeOut,
    SourceOut,
)
from app.api.schemas.exports import PensieveExportRequest
from app.api.schemas.people import (
    FaceprintOut,
    MicOut,
    PersonCreate,
    PersonDetailOut,
    PersonOut,
    PersonUpdate,
    SeatOut,
    VoiceprintOut,
)
from app.api.schemas.resources import ResourceOut, ResourceUpdate
from app.api.schemas.shows import ShowCreate, ShowDetailOut, ShowOut

__all__ = [
    "APIModel",
    "EditRevisionOut",
    "EpisodeCreate",
    "EpisodeDetailOut",
    "EpisodeOut",
    "FaceprintOut",
    "MicOut",
    "Page",
    "PensieveExportRequest",
    "PersonCreate",
    "PersonDetailOut",
    "PersonOut",
    "PersonUpdate",
    "ResourceOut",
    "ResourceUpdate",
    "SeatOut",
    "ShowCreate",
    "ShowDetailOut",
    "ShowOut",
    "SourceOut",
    "VoiceprintOut",
]
