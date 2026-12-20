"""Import every repository module so the registry covers every model."""

from app.repositories.auth import AuthSessionRepository, AuthTokenRepository, AuthUserRepository
from app.repositories.base import BaseRepository
from app.repositories.edit_project import (
    EditProjectRepository,
    EditProjectRevisionRepository,
)
from app.repositories.episode import EpisodeRepository, SourceRepository
from app.repositories.job import JobRepository
from app.repositories.label import LabelRepository
from app.repositories.match_event import MatchEventRepository
from app.repositories.model import ModelRepository
from app.repositories.person import (
    FaceprintRepository,
    MicRepository,
    PersonRepository,
    SeatRepository,
    VoiceprintRepository,
)
from app.repositories.registry import REPOSITORY_REGISTRY, register_repository
from app.repositories.resource import ResourceRepository
from app.repositories.season import SeasonRepository
from app.repositories.settings import (
    SettingsSecretRepository,
    SettingsStateRepository,
    SettingsValueRepository,
)
from app.repositories.show import ShowRepository
from app.repositories.track import (
    EpisodeSpeakerAuditRepository,
    FaceTrackRepository,
    PersonMatchRepository,
    SpeakerTurnRepository,
    TurnSpeakerEvidenceRepository,
)
from app.repositories.unit_of_work import UnitOfWork

__all__ = [
    "REPOSITORY_REGISTRY",
    "AuthSessionRepository",
    "AuthTokenRepository",
    "AuthUserRepository",
    "BaseRepository",
    "EditProjectRepository",
    "EpisodeSpeakerAuditRepository",
    "EditProjectRevisionRepository",
    "EpisodeRepository",
    "FaceTrackRepository",
    "FaceprintRepository",
    "JobRepository",
    "LabelRepository",
    "MatchEventRepository",
    "MicRepository",
    "ModelRepository",
    "PersonMatchRepository",
    "PersonRepository",
    "ResourceRepository",
    "SeatRepository",
    "SeasonRepository",
    "SettingsSecretRepository",
    "SettingsStateRepository",
    "SettingsValueRepository",
    "ShowRepository",
    "SourceRepository",
    "SpeakerTurnRepository",
    "TurnSpeakerEvidenceRepository",
    "UnitOfWork",
    "VoiceprintRepository",
    "register_repository",
]
