"""Schema package: one module per router plus shared transport types."""

from app.api.schemas.common import APIModel, Page
from app.api.schemas.edits import EditRevisionOut
from app.api.schemas.episodes import (
    EpisodeCreate,
    EpisodeDetailOut,
    EpisodeOut,
    EpisodeSeasonUpdate,
    SourceOut,
)
from app.api.schemas.exports import RosterExportBundleRequest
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
from app.api.schemas.seasons import SeasonCreate, SeasonOut, SeasonUpdate
from app.api.schemas.shows import ShowCreate, ShowDetailOut, ShowOut

__all__ = [
    "APIModel",
    "EditRevisionOut",
    "EpisodeCreate",
    "EpisodeDetailOut",
    "EpisodeOut",
    "EpisodeSeasonUpdate",
    "FaceprintOut",
    "MicOut",
    "Page",
    "RosterExportBundleRequest",
    "PersonCreate",
    "PersonDetailOut",
    "PersonOut",
    "PersonUpdate",
    "ResourceOut",
    "ResourceUpdate",
    "SeatOut",
    "SeasonCreate",
    "SeasonOut",
    "SeasonUpdate",
    "ShowCreate",
    "ShowDetailOut",
    "ShowOut",
    "SourceOut",
    "VoiceprintOut",
]
