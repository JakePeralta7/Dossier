"""Closed sets shared by the ORM, the services and the API.

Values match the ``CHECK`` constraints in revision ``0001`` exactly (see the
plan, section 6.1). The database stays ``text`` + ``CHECK``; these enums are the
Python comparison vocabulary and never become native Postgres enums.
"""

from __future__ import annotations

from enum import StrEnum


class EpisodeStatus(StrEnum):
    PENDING = "pending"
    INGESTING = "ingesting"
    READY = "ready"
    FAILED = "failed"


class SourceKind(StrEnum):
    ANGLE = "angle"
    MIC = "mic"
    MIXED = "mixed"


class TurnOrigin(StrEnum):
    MODEL = "model"
    HUMAN = "human"


class LabelKind(StrEnum):
    TURN = "turn"
    FACE = "face"
    PERSON = "person"
    SHOT = "shot"


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ModelKind(StrEnum):
    VOICE = "voice"
    FACE = "face"
    ASD = "asd"
