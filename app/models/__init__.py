"""Import every model module so all mappers and registry entries exist."""

from app.models.auth import AuthSession, AuthToken, AuthUser
from app.models.edit_project import EditProject, EditProjectRevision
from app.models.episode import Episode
from app.models.face_identity_match import FaceIdentityMatch
from app.models.face_track import FaceTrack
from app.models.faceprint import Faceprint
from app.models.job import Job
from app.models.label import Label
from app.models.match_event import MatchEvent
from app.models.mic import Mic
from app.models.model import Model
from app.models.person import Person
from app.models.person_match import PersonMatch
from app.models.registry import MODEL_REGISTRY, register_model
from app.models.season import Season
from app.models.seat import Seat
from app.models.settings import SettingsSecret, SettingsState, SettingsValue
from app.models.show import Show
from app.models.show_resource import ShowResource
from app.models.source import Source
from app.models.speaker_audit import EpisodeSpeakerAudit
from app.models.speaker_evidence import TurnSpeakerEvidence
from app.models.speaker_turn import SpeakerTurn
from app.models.voiceprint import Voiceprint

__all__ = [
    "MODEL_REGISTRY",
    "AuthSession",
    "AuthToken",
    "AuthUser",
    "EditProject",
    "EditProjectRevision",
    "Episode",
    "EpisodeSpeakerAudit",
    "FaceIdentityMatch",
    "FaceTrack",
    "Faceprint",
    "Job",
    "Label",
    "MatchEvent",
    "Mic",
    "Model",
    "Person",
    "PersonMatch",
    "Seat",
    "Season",
    "SettingsSecret",
    "SettingsState",
    "SettingsValue",
    "Show",
    "ShowResource",
    "Source",
    "SpeakerTurn",
    "TurnSpeakerEvidence",
    "Voiceprint",
    "register_model",
]
