"""Typed resource methods over registered operation ids.

Every method is a thin wrapper around ``executor.execute(operation_id, ...)``:
resources never build URLs and never touch the transport. Each class declares
``operation_ids`` for the ids its methods use; a test keeps that declaration in
sync with the code and the registry, and the contract check uses it to report
typed coverage.
"""

from __future__ import annotations

from collections.abc import Callable

from ..executor import OperationResult
from .catalog import (
    EpisodesResource,
    ResourcesResource,
    SeasonsResource,
    ShowsResource,
    StatsResource,
)
from .identity import IdentityResource
from .people import PeopleResource
from .pipeline import (
    ExportsResource,
    JobsResource,
    TracksResource,
    TrainingResource,
    TranscriptResource,
    TurnsResource,
)

__all__ = [
    "EpisodesResource",
    "ExportsResource",
    "IdentityResource",
    "JobsResource",
    "PeopleResource",
    "Resources",
    "ResourcesResource",
    "SeasonsResource",
    "ShowsResource",
    "StatsResource",
    "TracksResource",
    "TrainingResource",
    "TranscriptResource",
    "TurnsResource",
    "typed_operation_ids",
]

_RESOURCE_CLASSES = (
    ShowsResource,
    SeasonsResource,
    EpisodesResource,
    StatsResource,
    ResourcesResource,
    PeopleResource,
    IdentityResource,
    ExportsResource,
    JobsResource,
    TracksResource,
    TurnsResource,
    TranscriptResource,
    TrainingResource,
)


class Resources:
    """The resource namespaces exposed by :class:`DossierClient`."""

    def __init__(self, execute: Callable[..., OperationResult]) -> None:
        self.shows = ShowsResource(execute)
        self.seasons = SeasonsResource(execute)
        self.episodes = EpisodesResource(execute)
        self.stats = StatsResource(execute)
        self.resources = ResourcesResource(execute)
        self.people = PeopleResource(execute)
        self.identity = IdentityResource(execute)
        self.exports = ExportsResource(execute)
        self.jobs = JobsResource(execute)
        self.tracks = TracksResource(execute)
        self.turns = TurnsResource(execute)
        self.transcript = TranscriptResource(execute)
        self.training = TrainingResource(execute)


def typed_operation_ids() -> frozenset[str]:
    """Every operation id referenced by a typed resource method."""
    return frozenset(
        operation_id for resource in _RESOURCE_CLASSES for operation_id in resource.operation_ids
    )
