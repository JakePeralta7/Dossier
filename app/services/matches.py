"""Mapping use cases: cluster overview, human confirmation and enrollment.

``person_match`` is the boundary between a model guess and ground truth. Only a
row with ``confirmed`` set may reach :mod:`app.services.labels`. A confirmed
row always names a person, belongs to the episode's show and may reference a
face track from the same episode; anything else is a domain error, never a raw
database failure.
"""

from __future__ import annotations

import logging
import math
import re
import statistics
from collections import Counter, defaultdict
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, cast
from uuid import UUID, uuid4

import numpy as np
from sqlalchemy.exc import DBAPIError, IntegrityError

from app.checks import expected_embedding_dimension
from app.config import settings
from app.core.exceptions import (
    ConflictError,
    InvalidOperationError,
    NotFoundError,
)
from app.models.episode import Episode
from app.models.face_identity_match import FaceIdentityMatch
from app.models.face_track import FaceTrack
from app.models.faceprint import Faceprint
from app.models.match_event import MatchEvent
from app.models.person import Person
from app.models.person_match import PersonMatch
from app.models.seat import Seat
from app.models.source import Source
from app.models.speaker_turn import SpeakerTurn
from app.models.voiceprint import Voiceprint
from app.repositories.episode import EpisodeRepository, SourceRepository
from app.repositories.match_event import MatchEventRepository
from app.repositories.person import (
    FaceprintRepository,
    MicRepository,
    PersonRepository,
    SeatRepository,
    VoiceprintRepository,
)
from app.repositories.track import (
    FaceIdentityMatchRepository,
    FaceTrackRepository,
    PersonMatchRepository,
    SpeakerTurnRepository,
)
from app.repositories.unit_of_work import UnitOfWork
from app.services.base import BaseService
from app.services.face_clusters import (
    FaceClusterTrack,
    cannot_link,
    compute_face_clusters,
    pair_scores,
)
from app.services.face_scoring import (
    ASD_CORROBORATION_FLOOR,
    asd_vote_counts,
    centroid,
    corroboration_boosts,
    cosine,
    decide,
    fit_floor_margin,
    mic_lift,
    precision_recall_at_gate,
    rank_persons,
)
from app.services.identity import face_provenance_accepted
from app.services.labels import LabelExportResult, LabelService, Progress
from app.services.paths import resolve_workspace_prefix
from app.services.thresholds import (
    record_auto_assign_calibration,
    resolve_auto_assign_thresholds,
    resolve_face_thresholds,
)
from app.services.voiceprints import (
    load_voiceprint_entries_from_store,
)
from app.storage import datasets_store
from app.storage.base import ObjectStore

logger = logging.getLogger("dossier.matches")

# A stored Faceprint this close (cosine) to a new sample is the same face; the
# higher-quality vector wins. Not configurable: the dedupe rule is a property of
# the data model, not an operator preference.
FACE_PRINT_DEDUPE_COSINE = 0.90

# Seat-cascade episode enumeration: page size mirrors the repository
# default; the cap (100 pages = 10,000 episodes) bounds the loop
# provably and fails loudly instead of truncating the desired set.
_SHOW_EPISODE_PAGE_SIZE = 100
_SHOW_EPISODE_MAX_PAGES = 100


@dataclass(frozen=True, slots=True)
class MatchOverview:
    """One diarization cluster plus its current match, if any."""

    cluster: str
    match_id: UUID | None
    person_id: UUID | None
    person_name: str | None
    face_track_id: UUID | None
    score: float
    margin: float
    method: str
    confirmed: bool
    turn_count: int
    duration_s: float
    voiceprint: bool
    # Face evidence attached to the matched person, whichever side carries
    # it: a legacy ``face_track_id`` on this row, or a confirmed face-cluster
    # assignment to the same person in this episode (``face_identity_match``).
    face: bool = False
    # Dedicated-mic key for ``mic:<key>`` clusters, else ``None``.
    mic_key: str | None = None


# ---------------------------------------------------------------------------
# Mic-mapping template carry-over
#
# The preview proposes, never writes: voiceprint scores are not consulted
# anywhere in it (measured near-chance on bleed-heavy lav tracks). Only an
# agree row -- the latest prior episode's confirmed mic match and the
# mic-title prefill naming the same person, on a semantic (non-generic) mic
# key -- is pre-checkable. Everything else is an unchecked suggestion the
# operator reviews row by row before the attested confirm writes anything.

CarryoverTier = Literal[
    "agree", "template_only", "title_only", "slot_only", "conflict", "none"
]


@dataclass(frozen=True, slots=True)
class CarryoverPreviewRow:
    """One unconfirmed dedicated-mic cluster and its carry-over proposal."""

    cluster: str
    mic_key: str
    stream_index: int | None
    container: str | None
    proposed_person_id: UUID | None
    proposed_person_name: str | None
    template_person_id: UUID | None
    template_person_name: str | None
    title_person_id: UUID | None
    title_person_name: str | None
    tier: CarryoverTier
    reason: str
    precheckable: bool
    turn_count: int
    duration_s: float
    template_episode_id: UUID


@dataclass(frozen=True, slots=True)
class CarryoverPreview:
    """Previewed carry-over from the latest prior episode, or abstention.

    ``template_episode_id`` is ``None`` (and ``rows`` empty) when the show
    has no earlier episode to carry over from.
    """

    episode_id: UUID
    template_episode_id: UUID | None
    template_episode_title: str | None
    rows: tuple[CarryoverPreviewRow, ...]


@dataclass(frozen=True, slots=True)
class CarryoverSelection:
    """One operator-selected cluster-to-person pair to confirm."""

    cluster: str
    person_id: UUID


@dataclass(frozen=True, slots=True)
class CarryoverConfirmResult:
    """The match rows one attested carry-over batch confirmed."""

    template_episode_id: UUID
    matches: tuple[PersonMatch, ...]


@dataclass(frozen=True, slots=True)
class SplitResult:
    """The cluster a split produced and how many turns moved into it."""

    cluster: str
    moved: int


@dataclass(frozen=True, slots=True)
class FaceClusterOverview:
    """One cross-camera face identity cluster plus its person assignment."""

    key: str
    track_ids: tuple[UUID, ...]
    representative_track_id: UUID
    person_id: UUID | None
    person_name: str | None
    confirmed: bool
    mixed: bool
    embedding_ready: bool
    source_keys: tuple[str, ...]
    assignment_method: str | None = None
    auto_score: float | None = None
    auto_margin: float | None = None
    mic_lift: float | None = None
    asd_votes: int | None = None


@dataclass(frozen=True, slots=True)
class FaceClusterSuggestion:
    """A below-the-bar cluster pair the operator may merge, with reasons."""

    left_key: str
    right_key: str
    avg_cos: float | None
    min_cos: float | None
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class FaceClustersOverview:
    """The episode's face identity clusters, suggestions and exclusions."""

    clusters: tuple[FaceClusterOverview, ...]
    suggestions: tuple[FaceClusterSuggestion, ...]
    conflicts: tuple[tuple[UUID, UUID], ...]
    excluded_track_ids: tuple[UUID, ...]


@dataclass(frozen=True, slots=True)
class FaceAutoInfo:
    """Assignment provenance from the latest face event for a cluster.

    ``method`` is ``"auto"`` (auto-assign) or ``"enrol"`` (exemplar
    enrolment); manual stamps clear the entry, so a shown value always
    describes the assignment currently on the tracks.
    """

    person_id: UUID | None
    method: str
    score: float | None = None
    margin: float | None = None
    mic_lift: float | None = None
    asd_votes: int | None = None


@dataclass(frozen=True, slots=True)
class EnrollExemplarResult:
    """Outcome of enrolling one cluster as a person's face exemplar."""

    cluster: FaceClusterOverview
    faceprint_id: UUID | None
    faceprint_created: bool
    deduped: bool


@dataclass(frozen=True, slots=True)
class SeedCandidate:
    """One ranked seed-cluster proposal for a person, by mic lift."""

    cluster_key: str
    mic_lift: float | None
    samples: int
    assigned_person_id: UUID | None = None
    assigned_person_name: str | None = None


@dataclass(frozen=True, slots=True)
class SeedProposal:
    """Ranked exemplar candidates for one roster person (top three)."""

    person_id: UUID
    person_name: str
    mic_cluster: str | None
    candidates: tuple[SeedCandidate, ...]


@dataclass(frozen=True, slots=True)
class AutoAssignResultRow:
    """One cluster's auto-assign outcome: assigned, queued or suggest-only."""

    cluster_key: str
    route: str
    person_id: UUID | None = None
    person_name: str | None = None
    score: float | None = None
    margin: float | None = None
    runner_up_person_id: UUID | None = None
    runner_up_person_name: str | None = None
    runner_up_score: float | None = None
    mic_lift: float | None = None
    asd_votes: int | None = None
    asd_available: bool = False
    effective_floor: float | None = None
    reason: str = ""


@dataclass(frozen=True, slots=True)
class AutoAssignRun:
    """A whole-episode auto-assign pass with its resolved gate."""

    enabled: bool
    floor: float
    margin: float
    threshold_source: str
    results: tuple[AutoAssignResultRow, ...]


@dataclass(frozen=True, slots=True)
class AutoAssignFit:
    """Fitted thresholds plus the labelled evidence they came from."""

    floor: float
    margin: float
    model_id: UUID
    genuine_n: int
    impostor_n: int
    genuine_min: float | None
    impostor_max: float | None
    genuine_margin_min: float | None
    genuine_distinct_n: int = 0
    fit_precision: float = 0.0
    fit_recall: float = 0.0
    separable: bool = False
    enabled: bool = True


@dataclass(frozen=True, slots=True)
class DerivedSeat:
    """One seat row derived from assigned clusters' detection centres."""

    person_id: UUID
    person_name: str
    camera_key: str
    cx: float
    cy: float
    confidence: float
    samples: int
    created: bool


@dataclass(frozen=True, slots=True)
class DerivedSeatRemoved:
    """A derived seat deleted because its source assignments changed."""

    person_id: UUID
    person_name: str
    camera_key: str


@dataclass(frozen=True, slots=True)
class DeriveSeatsResult:
    """Derived seats written plus derived seats removed by reconciliation."""

    seats: tuple[DerivedSeat, ...]
    removed: tuple[DerivedSeatRemoved, ...]

@dataclass(slots=True)
class _FaceGrouping:
    """Loaded rows plus the current grouping, for reads and writes alike."""

    groups: tuple[tuple[str, tuple[FaceClusterTrack, ...]], ...]
    track_rows: dict[UUID, FaceTrack]
    assignments: dict[UUID, FaceIdentityMatch]
    people_names: dict[UUID, str]
    conflicts: tuple[tuple[UUID, UUID], ...]
    excluded_track_ids: tuple[UUID, ...]
    suggestions: tuple[FaceClusterSuggestion, ...]
    auto_info: dict[str, FaceAutoInfo]


class MatchService(BaseService):
    """Read and write confirmed cluster-to-person mappings."""

    def __init__(
        self,
        uow: UnitOfWork,
        *,
        datasets_dir: Path | None = None,
        store: ObjectStore | None = None,
        audit_recomputer: Callable[[UUID], Awaitable[None]] | None = None,
        resolution_recomputer: Callable[[UUID], Awaitable[None]] | None = None,
    ) -> None:
        super().__init__(uow)
        self._audit_recomputer = audit_recomputer
        self._resolution_recomputer = resolution_recomputer
        self._datasets_dir = Path(
            settings.datasets_dir if datasets_dir is None else datasets_dir
        )
        self._store = datasets_store(settings, injected=store)

    async def _refresh_speaker_audit(self, episode_id: UUID) -> None:
        # Post-commit speaker-audit recompute after any attribution
        # change. The hook does audio work (per-mic VAD) outside the
        # confirmation transaction; when no hook is wired (direct
        # service construction in tests/tasks) rows simply stay until
        # the next diarize or wired confirmation. A failure here must
        # not fail the confirmation that already committed: log it and
        # let the next trigger recompute idempotently.
        if self._audit_recomputer is None:
            return
        try:
            await self._audit_recomputer(episode_id)
        except Exception:
            logger.exception(
                "speaker audit recompute failed for episode %s", episode_id
            )

    async def _refresh_speaker_resolution(self, episode_id: UUID) -> None:
        # Post-commit resolution recompute after any attribution change
        # (voice matches move the mic step; face assignments move the
        # face-voice/ASD steps). Same boundary as the audit hook: a
        # failure logs and leaves the previous materialised attribution
        # in place for the next trigger to recompute idempotently.
        if self._resolution_recomputer is None:
            return
        try:
            await self._resolution_recomputer(episode_id)
        except Exception:
            logger.exception(
                "speaker resolution recompute failed for episode %s", episode_id
            )

    async def _refresh_attribution(self, episode_id: UUID) -> None:
        await self._refresh_speaker_audit(episode_id)
        await self._refresh_speaker_resolution(episode_id)

    # ------------------------------------------------------------------ reads

    async def require_episode(self, episode_id: UUID) -> Episode:
        return await self._uow.repository(Episode).require(episode_id)

    async def overview(self, episode_id: UUID) -> list[MatchOverview]:
        """Every cluster from the turns or an existing match, with turn stats."""

        await self.require_episode(episode_id)
        turns = await self._uow.repo(SpeakerTurnRepository).list_for_episode(
            episode_id
        )
        matches = {
            match.cluster: match
            for match in await self._uow.repo(
                PersonMatchRepository
            ).list_for_episode(episode_id)
        }

        stats: dict[str, tuple[int, float]] = {}
        counts: dict[str, int] = defaultdict(int)
        durations: dict[str, float] = defaultdict(float)
        for turn in turns:
            counts[turn.cluster] += 1
            durations[turn.cluster] += max(
                0.0,
                float(cast(Any, turn.end_s)) - float(cast(Any, turn.start_s)),
            )
        for cluster, count in counts.items():
            stats[cluster] = (count, durations[cluster])

        person_ids = {
            match.person_id
            for match in matches.values()
            if match.person_id is not None
        }
        people = {
            person.id: person
            for person in await self._uow.repo(PersonRepository).list_by_ids(
                person_ids
            )
        }
        # Voiceprint presence is show-scoped evidence: any episode of the
        # person counts, not only the episode being reviewed. This reads
        # presence only; no voiceprint scores are consulted here.
        voiceprint_person_ids = {
            voiceprint.person_id
            for voiceprint in await self._uow.repo(
                VoiceprintRepository
            ).list_for_persons(person_ids)
        }
        # Face evidence attaches to the person, separately from voice: a
        # confirmed face-cluster assignment to the same person in this
        # episode counts exactly like a legacy face track on the match row.
        # Excluded phantom tracks never count.
        episode_tracks = await self._uow.repo(
            FaceTrackRepository
        ).list_for_episode(episode_id)
        excluded_ids = {track.id for track in episode_tracks if track.excluded}
        face_person_ids = {
            assignment.person_id
            for assignment in await self._uow.repo(
                FaceIdentityMatchRepository
            ).list_for_episode(episode_id)
            if assignment.confirmed
            and assignment.person_id is not None
            and assignment.face_track_id not in excluded_ids
        }

        rows: list[MatchOverview] = []
        for cluster in sorted(set(stats) | set(matches)):
            match = matches.get(cluster)
            count, duration = stats.get(cluster, (0, 0.0))
            pid = match.person_id if match is not None else None
            person = people.get(pid) if pid is not None else None
            rows.append(
                MatchOverview(
                    cluster=cluster,
                    match_id=match.id if match is not None else None,
                    person_id=match.person_id if match is not None else None,
                    person_name=person.name if person is not None else None,
                    face_track_id=(
                        match.face_track_id if match is not None else None
                    ),
                    score=float(match.score) if match is not None else 0.0,
                    margin=float(match.margin) if match is not None else 0.0,
                    method=match.method if match is not None else "",
                    confirmed=bool(match.confirmed) if match is not None else False,
                    turn_count=count,
                    duration_s=duration,
                    voiceprint=pid is not None and pid in voiceprint_person_ids,
                    face=(
                        (
                            match is not None
                            and match.face_track_id is not None
                            and match.face_track_id not in excluded_ids
                        )
                        or (pid is not None and pid in face_person_ids)
                    ),
                    mic_key=cluster.removeprefix("mic:")
                    if cluster.startswith("mic:")
                    else None,
                )
            )
        return rows

    async def unresolved(self, episode_id: UUID) -> list[str]:
        """Clusters that are not cleared for export, with the missing evidence.

        One entry per cluster, ordered like :meth:`overview` so the 409 message
        is stable between calls.
        """

        return [
            f"{row.cluster} ({', '.join(missing)})"
            for row in await self.overview(episode_id)
            if (missing := _missing_evidence(row))
        ]

    async def require_cleared(self, episode_id: UUID) -> None:
        """Refuse export until every cluster has a complete, confirmed match."""

        blocked = await self.unresolved(episode_id)
        if blocked:
            raise ConflictError(
                "the episode is not ready to export; resolve every cluster "
                "first: " + "; ".join(blocked)
            )

    # ------------------------------------------------------- carry-over reads

    async def preview_carryover(self, episode_id: UUID) -> CarryoverPreview:
        """Propose mic carry-over from the latest prior episode; never writes.

        Rows exist only for this episode's unconfirmed ``mic:<key>`` clusters
        (diarizer ``S<n>`` clusters abstain entirely). The template is the
        latest prior episode of the same show by creation order, joined by
        exact mic key from its confirmed mic matches. Voiceprint scores are
        not consulted anywhere in this preview.
        """

        episode = await self.require_episode(episode_id)
        template = await self._carryover_template(episode)
        if template is None:
            return CarryoverPreview(
                episode_id=episode_id,
                template_episode_id=None,
                template_episode_title=None,
                rows=(),
            )
        template_title = template.title.strip() or None
        overview_rows = await self.overview(episode_id)
        mic_rows = [
            row
            for row in overview_rows
            if row.cluster.startswith("mic:") and not row.confirmed
        ]
        if not mic_rows:
            return CarryoverPreview(
                episode_id=episode_id,
                template_episode_id=template.id,
                template_episode_title=template_title,
                rows=(),
            )

        people = await self._uow.repo(PersonRepository).list_by_show(episode.show_id)
        mics_by_person: dict[UUID, list[str]] = defaultdict(list)
        for mic in await self._uow.repo(MicRepository).list_for_show(episode.show_id):
            mics_by_person[mic.person_id].append(mic.track_title)

        # Template proposals: confirmed mic matches of the template episode,
        # restricted to people who still belong to this show. A match naming
        # a departed or foreign person proposes nobody.
        template_matches = await self._uow.repo(
            PersonMatchRepository
        ).list_for_episode(template.id)
        template_people = {
            person.id: person
            for person in await self._uow.repo(PersonRepository).list_by_ids(
                {
                    match.person_id
                    for match in template_matches
                    if match.person_id is not None
                }
            )
        }
        template_by_cluster: dict[str, Person] = {}
        for match in template_matches:
            if not (match.confirmed and match.cluster.startswith("mic:")):
                continue
            if match.person_id is None:
                continue
            person = template_people.get(match.person_id)
            if person is None or person.show_id != episode.show_id:
                continue
            template_by_cluster[match.cluster] = person

        def _mic_sources(rows: Sequence[Source]) -> dict[str, Source]:
            return {
                source.key: source for source in rows if source.kind == "mic"
            }

        current_sources = _mic_sources(
            await self._uow.repo(SourceRepository).list_for_episode(episode_id)
        )
        template_sources = _mic_sources(
            await self._uow.repo(SourceRepository).list_for_episode(template.id)
        )
        # Stream-index fallback, only consulted when the exact key has no
        # template match (a renamed mic). First source per index wins, in
        # the repository's deterministic (kind, key, id) order.
        template_by_index: dict[int, Person] = {}
        for source in template_sources.values():
            if source.stream_index is None:
                continue
            person = template_by_cluster.get(f"mic:{source.key}")
            if person is not None and source.stream_index not in template_by_index:
                template_by_index[source.stream_index] = person

        rows: list[CarryoverPreviewRow] = []
        for row in mic_rows:
            mic_key = row.cluster.removeprefix("mic:")
            source_at_key: Source | None = current_sources.get(mic_key)
            exact = template_by_cluster.get(row.cluster)
            indexed: Person | None = None
            if (
                exact is None
                and source_at_key is not None
                and source_at_key.stream_index is not None
            ):
                indexed = template_by_index.get(source_at_key.stream_index)
            title = _carryover_title_person(mic_key, people, mics_by_person)
            tier, proposed, reason = _carryover_tier(
                exact=exact, indexed=indexed, title=title, mic_key=mic_key
            )
            rows.append(
                CarryoverPreviewRow(
                    cluster=row.cluster,
                    mic_key=mic_key,
                    stream_index=(
                        source_at_key.stream_index if source_at_key is not None else None
                    ),
                    container=(
                        _container_basename(source_at_key.path)
                        if source_at_key is not None
                        else None
                    ),
                    proposed_person_id=proposed.id if proposed else None,
                    proposed_person_name=proposed.name if proposed else None,
                    template_person_id=exact.id if exact else None,
                    template_person_name=exact.name if exact else None,
                    title_person_id=title.id if title else None,
                    title_person_name=title.name if title else None,
                    tier=tier,
                    reason=reason,
                    precheckable=tier == "agree",
                    turn_count=row.turn_count,
                    duration_s=row.duration_s,
                    template_episode_id=template.id,
                )
            )
        return CarryoverPreview(
            episode_id=episode_id,
            template_episode_id=template.id,
            template_episode_title=template_title,
            rows=tuple(rows),
        )

    # ------------------------------------------------------ carry-over writes

    async def confirm_carryover(
        self,
        episode_id: UUID,
        selections: Sequence[CarryoverSelection],
        *,
        attested: bool,
    ) -> CarryoverConfirmResult:
        """Confirm selected mic pairs in one transaction, or write nothing.

        The operator must explicitly attest that cast and mic seating match
        the template episode. Every selection is validated before any row is
        written (episode lock, known dedicated-mic cluster, same-show
        person, no already-confirmed cluster, one person per batch), so a
        refused batch is atomic. Confirmed rows carry a distinct
        ``carryover:<template_episode_id>`` method, never ``human``;
        provenance lands in one MatchEvent per cluster and attribution is
        refreshed once after commit, exactly like :meth:`upsert`.
        """

        if not attested:
            raise InvalidOperationError(
                "confirming carried-over mic mappings requires attesting "
                "that the cast and mic seating match the template episode"
            )
        if not selections:
            raise InvalidOperationError("select at least one mic mapping to confirm")
        names: list[str] = []
        seen_persons: set[UUID] = set()
        for selection in selections:
            name = selection.cluster.strip()
            if not name:
                raise InvalidOperationError("cluster must not be empty")
            if name in names:
                raise InvalidOperationError(
                    f"cluster {name!r} is selected more than once"
                )
            names.append(name)
            if selection.person_id in seen_persons:
                raise InvalidOperationError(
                    "each person may be selected only once in a carry-over batch"
                )
            seen_persons.add(selection.person_id)

        matches_repo = self._uow.repo(PersonMatchRepository)
        confirmed_matches: list[PersonMatch] = []
        try:
            async with self._uow.transaction():
                episode = await self._lock_episode(episode_id)
                template = await self._carryover_template(episode)
                if template is None:
                    raise InvalidOperationError(
                        "this show has no earlier episode to carry mic "
                        "mappings over from"
                    )
                # Validate the whole batch before writing a single row.
                existing_by_cluster: dict[str, PersonMatch | None] = {}
                person_by_cluster: dict[str, Person] = {}
                for name, selection in zip(names, selections, strict=True):
                    if not name.startswith("mic:"):
                        raise InvalidOperationError(
                            "carry-over applies only to dedicated mic "
                            f"clusters, not {name!r}"
                        )
                    await self._require_known_cluster(episode_id, name)
                    existing = await matches_repo.for_cluster(episode_id, name)
                    if existing is not None and existing.confirmed:
                        raise InvalidOperationError(
                            f"cluster {name!r} is already confirmed"
                        )
                    existing_by_cluster[name] = existing
                    person = await self._uow.repository(Person).require(
                        selection.person_id
                    )
                    if person.show_id != episode.show_id:
                        raise InvalidOperationError(
                            "the person belongs to a different show"
                        )
                    person_by_cluster[name] = person
                sources_by_key = {
                    source.key: source
                    for source in await self._uow.repo(
                        SourceRepository
                    ).list_for_episode(episode_id)
                    if source.kind == "mic"
                }
                method = f"carryover:{template.id}"
                for name in names:
                    person = person_by_cluster[name]
                    existing = existing_by_cluster[name]
                    before = _match_snapshot(existing)
                    match = existing
                    if match is None:
                        match = await matches_repo.add(
                            PersonMatch(episode_id=episode_id, cluster=name)
                        )
                    match.person_id = person.id
                    # A legacy face track on the row is face evidence, not
                    # part of the mic mapping: carry-over never clears it.
                    match.confirmed = True
                    match.method = method
                    match.score = 1.0
                    match.margin = 1.0
                    await self._uow.session.flush()
                    await self._uow.session.refresh(match)
                    source = sources_by_key.get(name.removeprefix("mic:"))
                    await self._record_event(
                        episode_id=episode_id,
                        cluster=match.cluster,
                        action="confirm",
                        person_id=match.person_id,
                        face_track_id=match.face_track_id,
                        payload={
                            "before": before,
                            "after": _match_snapshot(match),
                            "carryover_from": str(template.id),
                            "slot": {
                                "key": name.removeprefix("mic:"),
                                "stream_index": (
                                    source.stream_index if source is not None else None
                                ),
                                "container": (
                                    _container_basename(source.path)
                                    if source is not None
                                    else None
                                ),
                            },
                        },
                    )
                    confirmed_matches.append(match)
        except DBAPIError as exc:
            if not _is_retryable(exc):
                raise
            raise ConflictError(
                "the mic mappings were updated concurrently; retry the operation"
            ) from exc
        await self._refresh_attribution(episode_id)
        return CarryoverConfirmResult(
            template_episode_id=template.id,
            matches=tuple(confirmed_matches),
        )

    # ------------------------------------------------------------------ writes

    async def upsert(
        self,
        episode_id: UUID,
        cluster: str,
        *,
        person_id: UUID | None = None,
        face_track_id: UUID | None = None,
        confirmed: bool = False,
    ) -> PersonMatch:
        """Create or replace the match row for one cluster.

        Assignments are replaced as a whole: ``person_id=None`` clears the
        person, ``face_track_id=None`` clears the face track, and confirming
        records the human decision (``method="human"``, score and margin 1.0).
        """

        name = cluster.strip()
        if not name:
            raise InvalidOperationError("cluster must not be empty")

        matches = self._uow.repo(PersonMatchRepository)
        try:
            async with self._uow.transaction():
                # Lock first, then read: a concurrent stamp or merge for this
                # episode cannot change the row between our read and write.
                episode = await self._lock_episode(episode_id)
                await self._require_known_cluster(episode_id, name)
                existing = await matches.for_cluster(episode_id, name)

                person = None
                if person_id is not None:
                    person = await self._uow.repository(Person).require(person_id)
                    if person.show_id != episode.show_id:
                        raise InvalidOperationError(
                            "the person belongs to a different show"
                        )

                track = None
                if face_track_id is not None:
                    track = await self._uow.repository(FaceTrack).require(
                        face_track_id
                    )
                    if track.episode_id != episode_id:
                        raise InvalidOperationError(
                            "the face track belongs to a different episode"
                        )

                if confirmed and person is None:
                    raise InvalidOperationError(
                        "a match must name a person before it can be confirmed"
                    )

                before = _match_snapshot(existing)
                match = existing
                if match is None:
                    match = await matches.add(
                        PersonMatch(episode_id=episode_id, cluster=name)
                    )
                match.person_id = person.id if person is not None else None
                match.face_track_id = track.id if track is not None else None
                match.confirmed = bool(confirmed)
                if confirmed:
                    match.method = "human"
                    match.score = 1.0
                    match.margin = 1.0
                await self._uow.session.flush()
                await self._uow.session.refresh(match)
                if (
                    confirmed
                    and settings.face_embed_backend
                    and match.person_id is not None
                    and track is not None
                    and track.embedding is not None
                ):
                    await self._sync_faceprint(
                        person_id=match.person_id,
                        episode_id=episode_id,
                        track=track,
                    )
                await self._record_event(
                    episode_id=episode_id,
                    cluster=match.cluster,
                    action="confirm" if confirmed else "assign",
                    person_id=match.person_id,
                    face_track_id=match.face_track_id,
                    payload={
                        "before": before,
                        "after": _match_snapshot(match),
                    },
                )
        except DBAPIError as exc:
            if not _is_retryable(exc):
                raise
            raise ConflictError(
                f"cluster {name!r} was updated concurrently; retry the operation"
            ) from exc
        await self._refresh_attribution(episode_id)
        return match

    async def merge_clusters(
        self, episode_id: UUID, from_cluster: str, into_cluster: str
    ) -> int:
        """Move every turn from one diarization cluster into another.

        This is the human repair for a split speaker. Both clusters must already
        exist in the episode; a confirmed match whose person differs from the
        target is refused rather than silently overwritten.
        """

        source = from_cluster.strip()
        target = into_cluster.strip()
        if not source or not target:
            raise InvalidOperationError("both clusters are required")
        if source == target:
            raise InvalidOperationError("choose two different clusters")

        turns_repo = self._uow.repo(SpeakerTurnRepository)
        matches_repo = self._uow.repo(PersonMatchRepository)
        moved = 0
        try:
            async with self._uow.transaction():
                await self._lock_episode(episode_id)
                turns = await turns_repo.list_for_episode(episode_id)
                matches = await matches_repo.list_for_episode(episode_id)
                known = {turn.cluster for turn in turns} | {
                    match.cluster for match in matches
                }
                # A duplicate merge that lost the race finds the source gone
                # after waiting for the lock; that is a retryable conflict.
                if source not in known:
                    raise ConflictError(
                        f"cluster {source!r} no longer exists in this episode; "
                        "retry the operation"
                    )
                if target not in known:
                    raise InvalidOperationError(
                        f"cluster {target!r} has no speaker turns in this episode"
                    )

                source_match = next(
                    (match for match in matches if match.cluster == source), None
                )
                target_match = next(
                    (match for match in matches if match.cluster == target), None
                )
                if (
                    source_match is not None
                    and target_match is not None
                    and source_match.person_id is not None
                    and target_match.person_id is not None
                    and source_match.person_id != target_match.person_id
                ):
                    raise InvalidOperationError(
                        "the clusters are already mapped to different people; "
                        "clear one match before merging"
                    )

                before = {
                    "source": _match_snapshot(source_match),
                    "target": _match_snapshot(target_match),
                }
                moved_turn_ids = [
                    turn.id for turn in turns if turn.cluster == source
                ]
                for turn in turns:
                    if turn.cluster == source:
                        turn.cluster = target
                if source_match is not None:
                    if target_match is None:
                        source_match.cluster = target
                        target_match = source_match
                    else:
                        if target_match.person_id is None:
                            target_match.person_id = source_match.person_id
                            target_match.face_track_id = (
                                source_match.face_track_id
                            )
                            target_match.confirmed = source_match.confirmed
                            target_match.method = source_match.method
                            target_match.score = source_match.score
                            target_match.margin = source_match.margin
                        await self._uow.session.delete(source_match)
                await self._uow.session.flush()
                await self._record_event(
                    episode_id=episode_id,
                    cluster=target,
                    action="merge",
                    person_id=(
                        target_match.person_id
                        if target_match is not None
                        else None
                    ),
                    face_track_id=(
                        target_match.face_track_id
                        if target_match is not None
                        else None
                    ),
                    from_cluster=source,
                    payload={
                        "moved_turn_ids": [
                            str(turn_id) for turn_id in moved_turn_ids
                        ],
                        "moved": len(moved_turn_ids),
                        "before": before,
                        "after": _match_snapshot(target_match),
                    },
                )
                moved = len(moved_turn_ids)
        except DBAPIError as exc:
            if not _is_retryable(exc):
                raise
            raise ConflictError(
                f"merge of {source!r} into {target!r} was updated concurrently; "
                "retry the operation"
            ) from exc
        logger.info(
            "merged cluster %s into %s for episode %s (%d turns)",
            source,
            target,
            episode_id,
            moved,
        )
        await self._refresh_attribution(episode_id)
        return moved

    async def unconfirm(self, episode_id: UUID, cluster: str) -> PersonMatch:
        """Keep the assignment as a suggestion but stop exporting it."""

        name = cluster.strip()
        if not name:
            raise InvalidOperationError("cluster must not be empty")
        matches = self._uow.repo(PersonMatchRepository)
        try:
            async with self._uow.transaction():
                await self._lock_episode(episode_id)
                existing = await matches.for_cluster(episode_id, name)
                if existing is None:
                    raise NotFoundError("match", f"{episode_id}/{name}")
                before = _match_snapshot(existing)
                existing.confirmed = False
                await self._uow.session.flush()
                await self._uow.session.refresh(existing)
                await self._record_event(
                    episode_id=episode_id,
                    cluster=name,
                    action="unconfirm",
                    person_id=existing.person_id,
                    face_track_id=existing.face_track_id,
                    payload={
                        "before": before,
                        "after": _match_snapshot(existing),
                    },
                )
        except DBAPIError as exc:
            if not _is_retryable(exc):
                raise
            raise ConflictError(
                f"cluster {name!r} was updated concurrently; retry the operation"
            ) from exc
        await self._refresh_attribution(episode_id)
        return existing

    async def split_cluster(
        self,
        episode_id: UUID,
        cluster: str,
        turn_ids: list[UUID],
        new_cluster: str | None = None,
    ) -> SplitResult:
        """Move selected turns of one cluster into a new cluster.

        Every turn must belong to ``cluster``. The new cluster gets a
        deterministic free name (``<cluster>:s<n>``) unless one is supplied and
        keeps an unconfirmed match with no person or face so the reviewer must
        identify it again.
        """

        source = cluster.strip()
        if not source:
            raise InvalidOperationError("cluster must not be empty")
        requested = new_cluster.strip() if new_cluster is not None else None
        if new_cluster is not None and not requested:
            raise InvalidOperationError("new cluster must not be empty")
        ordered = list(dict.fromkeys(turn_ids))
        if not ordered:
            raise InvalidOperationError("choose at least one turn to split")

        turns_repo = self._uow.repo(SpeakerTurnRepository)
        matches_repo = self._uow.repo(PersonMatchRepository)
        try:
            async with self._uow.transaction():
                await self._lock_episode(episode_id)
                turns = await turns_repo.list_for_episode(episode_id)
                matches = await matches_repo.list_for_episode(episode_id)
                known = {turn.cluster for turn in turns} | {
                    match.cluster for match in matches
                }
                # A merge that won the race removed the source while this split
                # waited for the lock: retry against the new layout.
                if source not in known:
                    raise ConflictError(
                        f"cluster {source!r} no longer exists in this episode; "
                        "retry the operation"
                    )

                by_id = {turn.id: turn for turn in turns}
                selected: list[SpeakerTurn] = []
                for turn_id in ordered:
                    turn = by_id.get(turn_id)
                    if turn is None or turn.cluster != source:
                        raise InvalidOperationError(
                            f"turn {turn_id} does not belong to cluster "
                            f"{source!r}"
                        )
                    selected.append(turn)

                target = requested
                if target is None:
                    index = 1
                    while f"{source}:s{index}" in known:
                        index += 1
                    target = f"{source}:s{index}"
                elif target == source:
                    raise InvalidOperationError(
                        "choose a different cluster name"
                    )
                elif target in known:
                    # Never reuse a cluster that already has turns or a match:
                    # resetting its match would discard a human identification.
                    raise InvalidOperationError(
                        f"cluster {target!r} already exists in this episode"
                    )

                source_match = next(
                    (match for match in matches if match.cluster == source), None
                )
                before = {
                    "source": _match_snapshot(source_match),
                    "target": None,
                }
                selected_ids = {turn.id for turn in selected}
                emptied = not any(
                    turn.cluster == source and turn.id not in selected_ids
                    for turn in turns
                )
                if (
                    emptied
                    and source_match is not None
                    and source_match.confirmed
                ):
                    raise InvalidOperationError(
                        f"cluster {source!r} is confirmed and would be emptied; "
                        "merge it into another cluster instead"
                    )

                for turn in selected:
                    turn.cluster = target
                target_match = await matches_repo.add(
                    PersonMatch(episode_id=episode_id, cluster=target)
                )
                await self._uow.session.flush()
                await self._uow.session.refresh(target_match)
                source_outcome = None
                if source_match is not None:
                    if emptied:
                        await matches_repo.delete(source_match)
                        source_outcome = "deleted"
                    else:
                        source_outcome = "kept"
                await self._record_event(
                    episode_id=episode_id,
                    cluster=target,
                    action="split",
                    from_cluster=source,
                    payload={
                        "moved_turn_ids": [
                            str(turn.id) for turn in selected
                        ],
                        "moved": len(selected),
                        "source_match": source_outcome,
                        "before": before,
                        "after": _match_snapshot(target_match),
                    },
                )
                result = SplitResult(cluster=target, moved=len(selected))
        except DBAPIError as exc:
            if not _is_retryable(exc):
                raise
            raise ConflictError(
                f"split of {source!r} was updated concurrently; retry the operation"
            ) from exc
        await self._refresh_attribution(episode_id)
        return result

    # ---------------------------------------------------------- face clusters

    async def face_clusters(self, episode_id: UUID) -> FaceClustersOverview:
        """Identity clusters over the episode's face tracks, with assignments.

        Grouping is recomputed deterministically on every call (precision-
        first constrained agglomeration over embeddings, operator overrides
        replayed as must-/cannot-links); assignments are read from the
        per-track ``face_identity_match`` rows. Grouping and person mapping
        stay separate acts: merging clusters never assigns a person.
        """

        episode = await self.require_episode(episode_id)
        grouping = await self._face_grouping(episode)
        return self._face_overview(grouping)

    async def assign_face_cluster(
        self,
        episode_id: UUID,
        cluster_key: str,
        *,
        person_id: UUID | None = None,
        confirmed: bool = False,
    ) -> FaceClusterOverview:
        """Attach one face cluster to a person (or clear it), per track.

        Every member track gets the same assignment row outcome, so the
        attachment travels with the track if the grouping later changes.
        Confirming also syncs a faceprint sample from the cluster's best
        track, exactly like a confirmed voice match with a face track does.
        """

        key = cluster_key.strip()
        if not key:
            raise InvalidOperationError("face cluster key must not be empty")
        assignments = self._uow.repo(FaceIdentityMatchRepository)
        try:
            async with self._uow.transaction():
                episode = await self._lock_episode(episode_id)
                grouping = await self._face_grouping(episode)
                group = self._group_by_key(grouping, key)

                person = None
                if person_id is not None:
                    person = await self._uow.repository(Person).require(person_id)
                    if person.show_id != episode.show_id:
                        raise InvalidOperationError(
                            "the person belongs to a different show"
                        )
                if confirmed and person is None:
                    raise InvalidOperationError(
                        "a face cluster must name a person before it can be confirmed"
                    )

                before = {
                    str(track.id): _face_assignment_snapshot(
                        grouping.assignments.get(track.id)
                    )
                    for track in group
                }
                for track in group:
                    row = grouping.assignments.get(track.id)
                    if row is None:
                        row = await assignments.add(
                            FaceIdentityMatch(
                                episode_id=episode_id, face_track_id=track.id
                            )
                        )
                        grouping.assignments[track.id] = row
                    row.person_id = person.id if person is not None else None
                    row.confirmed = bool(confirmed)
                await self._uow.session.flush()

                representative = grouping.track_rows[
                    self._representative(group).id
                ]
                if (
                    confirmed
                    and person is not None
                    and settings.face_embed_backend
                    and representative.embedding is not None
                ):
                    await self._sync_faceprint(
                        person_id=person.id,
                        episode_id=episode_id,
                        track=representative,
                    )
                await self._record_event(
                    episode_id=episode_id,
                    cluster=key,
                    action="face_confirm" if confirmed else "face_assign",
                    person_id=person.id if person is not None else None,
                    face_track_id=representative.id,
                    payload={
                        "before": before,
                        "after": {
                            "person_id": str(person.id) if person else None,
                            "confirmed": bool(confirmed),
                        },
                    },
                )
                refreshed = await self._face_grouping(episode)
                await self._apply_derived_seats(episode, refreshed)
                result = self._cluster_overview(
                    refreshed, self._group_by_key(refreshed, key)
                )
        except DBAPIError as exc:
            if not _is_retryable(exc):
                raise
            raise ConflictError(
                f"face cluster {key!r} was updated concurrently; retry the operation"
            ) from exc

        await self._refresh_speaker_resolution(episode_id)
        return result

    async def enrol_face_exemplar(
        self, episode_id: UUID, cluster_key: str, *, person_id: UUID
    ) -> EnrollExemplarResult:
        """Enrol one cluster as a person's face exemplar (seed).

        The operator asserts this cluster is the person: every member track
        is confirmed to them and a faceprint is synced from the cluster's
        representative track through the same pooled embedding
        ``embed_faces`` produced and the same dedupe rule a manual confirm
        uses (one sample per person/model/episode; a stored sample at
        cosine >= 0.90 is the same face). Re-enrolling the same
        cluster/person therefore creates no duplicate faceprint. A cluster
        without a provenance-accepted embedding cannot enrol: run
        ``embed_faces`` first. Auto-assigned clusters are never enrolled by
        this path, so a seed can never trivially re-match itself.
        """

        key = cluster_key.strip()
        if not key:
            raise InvalidOperationError("face cluster key must not be empty")
        if not settings.face_embed_backend:
            raise InvalidOperationError(
                "face identity is not enabled; set DOSSIER_FACE_EMBED_BACKEND "
                "and DOSSIER_FACE_EMBED_MODEL_PATH to enrol an exemplar"
            )
        assignments = self._uow.repo(FaceIdentityMatchRepository)
        faceprints = self._uow.repo(FaceprintRepository)
        try:
            async with self._uow.transaction():
                episode = await self._lock_episode(episode_id)
                grouping = await self._face_grouping(episode)
                group = self._group_by_key(grouping, key)
                person = await self._uow.repository(Person).require(person_id)
                if person.show_id != episode.show_id:
                    raise InvalidOperationError(
                        "the person belongs to a different show"
                    )
                representative = grouping.track_rows[self._representative(group).id]
                if representative.embedding is None or not face_provenance_accepted(
                    representative.embedding_model,
                    settings.face_embed_backend,
                    getattr(representative, "embedding_dim", None),
                ):
                    raise InvalidOperationError(
                        f"face cluster {key!r} has no usable face embedding; "
                        "run embed_faces first"
                    )
                before = {
                    str(track.id): _face_assignment_snapshot(
                        grouping.assignments.get(track.id)
                    )
                    for track in group
                }
                model_name = str(settings.face_embed_backend or "arcface")
                existing_ids = {
                    row.id
                    for row in await faceprints.list_for_scope(
                        person.id, model_name, episode_id
                    )
                }
                print_row = await self._sync_faceprint(
                    person_id=person.id, episode_id=episode_id, track=representative
                )
                if print_row is None:
                    raise InvalidOperationError(
                        f"face cluster {key!r} has no usable face embedding; "
                        "run embed_faces first"
                    )
                created = print_row.id not in existing_ids
                for track in group:
                    row = grouping.assignments.get(track.id)
                    if row is None:
                        row = await assignments.add(
                            FaceIdentityMatch(
                                episode_id=episode_id, face_track_id=track.id
                            )
                        )
                        grouping.assignments[track.id] = row
                    row.person_id = person.id
                    row.confirmed = True
                await self._uow.session.flush()
                await self._record_event(
                    episode_id=episode_id,
                    cluster=key,
                    action="face_confirm",
                    person_id=person.id,
                    face_track_id=representative.id,
                    payload={
                        "before": before,
                        "after": {"person_id": str(person.id), "confirmed": True},
                        "enrol_exemplar": True,
                        "faceprint_id": str(print_row.id),
                        "faceprint_created": created,
                        "deduped": not created,
                    },
                )
                refreshed = await self._face_grouping(episode)
                await self._apply_derived_seats(episode, refreshed)
                result = EnrollExemplarResult(
                    cluster=self._cluster_overview(
                        refreshed, self._group_by_key(refreshed, key)
                    ),
                    faceprint_id=print_row.id,
                    faceprint_created=created,
                    deduped=not created,
                )
        except DBAPIError as exc:
            if not _is_retryable(exc):
                raise
            raise ConflictError(
                f"face cluster {key!r} was updated concurrently; retry the operation"
            ) from exc

        await self._refresh_speaker_resolution(episode_id)
        return result

    async def _mic_cluster_by_person(
        self, episode_id: UUID
    ) -> dict[UUID, str]:
        matches = await self._uow.repo(PersonMatchRepository).list_for_episode(
            episode_id
        )
        by_person: dict[UUID, str] = {}
        for match in matches:
            if (
                match.confirmed
                and match.person_id is not None
                and match.cluster.startswith("mic:")
            ):
                by_person.setdefault(match.person_id, match.cluster)
        return by_person

    async def seed_proposals(self, episode_id: UUID) -> list[SeedProposal]:
        """Rank seed clusters per person by per-camera mic-timing lift.

        The proposal is advisory: it ranks clusters by how often their
        per-frame detections fall inside the person's confirmed mic turns,
        normalised against every track on the same camera. On lav-bleed
        episodes every mic is hot most of the time and lifts sit near
        zero, so the ranking carries little information; the operator
        still confirms (or picks another cluster) via enrolment.
        """

        episode = await self.require_episode(episode_id)
        grouping = await self._face_grouping(episode)
        turns = await self._uow.repo(SpeakerTurnRepository).list_for_episode(
            episode_id
        )
        mic_by_person = await self._mic_cluster_by_person(episode_id)
        people = await self._uow.repo(PersonRepository).list_by_show(episode.show_id)
        all_tracks = [track for _key, group in grouping.groups for track in group]
        baseline = _samples_by_camera(all_tracks)
        intervals_by_mic: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for turn in turns:
            intervals_by_mic[turn.cluster].append(
                (float(cast(Any, turn.start_s)), float(cast(Any, turn.end_s)))
            )
        overviews = {
            key: self._cluster_overview(grouping, group)
            for key, group in grouping.groups
        }
        proposals: list[SeedProposal] = []
        for person in people:
            mic_cluster = mic_by_person.get(person.id)
            candidates: list[SeedCandidate] = []
            if mic_cluster is not None:
                intervals = intervals_by_mic.get(mic_cluster, [])
                for key, group in grouping.groups:
                    samples = _samples_by_camera(group)
                    lift = mic_lift(samples, baseline, intervals)
                    total = sum(len(values) for values in samples.values())
                    overview = overviews[key]
                    candidates.append(
                        SeedCandidate(
                            cluster_key=key,
                            mic_lift=round(lift, 4) if lift is not None else None,
                            samples=total,
                            assigned_person_id=overview.person_id,
                            assigned_person_name=overview.person_name,
                        )
                    )
                candidates.sort(
                    key=lambda c: (
                        -(c.mic_lift if c.mic_lift is not None else -1.0),
                        -c.samples,
                        c.cluster_key,
                    )
                )
                candidates = candidates[:3]
            proposals.append(
                SeedProposal(
                    person_id=person.id,
                    person_name=str(person.name),
                    mic_cluster=mic_cluster,
                    candidates=tuple(candidates),
                )
            )
        proposals.sort(key=lambda p: (p.person_name, str(p.person_id)))
        return proposals
    async def _enrolled_centroids(
        self, show_id: UUID
    ) -> dict[UUID, tuple[str, tuple[float, ...] | None]]:
        """Per-person faceprint centroids for the configured embed model."""
        backend = settings.face_embed_backend
        if not backend:
            return {}
        rows = await self._uow.repo(FaceprintRepository).list_for_show(
            show_id, backend
        )
        by_person: dict[UUID, tuple[str, list[list[float]]]] = {}
        for person_id, person_name, embedding in rows:
            _name, samples = by_person.setdefault(
                person_id, (str(person_name), [])
            )
            samples.append(embedding)
        return {
            person_id: (name, centroid(samples))
            for person_id, (name, samples) in by_person.items()
        }

    async def fit_auto_assign_thresholds(self, episode_id: UUID) -> AutoAssignFit:
        """Fit floor+margin on labelled clusters and store them on the model.

        Genuine examples are out-of-sample scores only: a confirmed
        cluster against its person's faceprints excluding any print synced
        from that cluster's representative track (cosine >= 0.999 to the
        representative embedding), plus centroid cosines between distinct
        confirmed clusters of the same person. Impostor examples are every
        confirmed cluster scored against every other enrolled person. The
        bar itself is the midpoint rule in
        :func:`app.services.face_scoring.fit_floor_margin`. Fitted values
        are recorded under ``face_floor``/``face_margin`` in the face
        model's ``metrics["thresholds"]`` (see
        :func:`app.services.thresholds.record_auto_assign_calibration`);
        the ``match_floor`` keys the clustering bars read are untouched.
        """

        episode = await self.require_episode(episode_id)
        grouping = await self._face_grouping(episode)
        persons = await self._enrolled_centroids(episode.show_id)
        overviews = [self._cluster_overview(grouping, group) for _k, group in grouping.groups]
        group_by_key = dict(grouping.groups)
        def _operator_confirmed(ov: FaceClusterOverview) -> bool:
            # Auto-assigned clusters are not labels: counting them would
            # let the fit reinforce its own previous decisions.
            if not ov.confirmed or ov.person_id is None:
                return False
            info = grouping.auto_info.get(ov.key)
            return not (
                info is not None
                and info.method == "auto"
                and info.person_id == ov.person_id
            )

        confirmed = [ov for ov in overviews if _operator_confirmed(ov)]
        auto_excluded_n = sum(
            1
            for ov in overviews
            if ov.confirmed and ov.person_id is not None and not _operator_confirmed(ov)
        )
        genuine_raw_n = 0
        # Distinct genuine relationships, keyed by unordered cluster-pair
        # identity. The print (leave-one-out) path and the cross-centroid
        # path score the SAME relationship for a pair of clusters, so they
        # are deduplicated here: raw candidate count is reported alongside
        # the distinct count, and the cross-centroid score represents the
        # pair when both paths fire.
        genuine_by_pair: dict[tuple[str, ...], float] = {}
        margin_by_pair: dict[tuple[str, ...], float] = {}

        def record_pair(
            pair_key: tuple[str, ...], score: float, margin: float, *, prefer: bool
        ) -> None:
            nonlocal genuine_raw_n
            genuine_raw_n += 1
            if prefer or pair_key not in genuine_by_pair:
                genuine_by_pair[pair_key] = score
                margin_by_pair[pair_key] = margin

        impostors: list[float] = []
        impostor_max_by_key: dict[str, float] = {}
        centroid_by_key: dict[str, tuple[float, ...]] = {}
        prints = self._uow.repo(FaceprintRepository)
        person_clusters: dict[UUID, list[str]] = defaultdict(list)
        for overview in confirmed:
            assert overview.person_id is not None
            person_clusters[overview.person_id].append(overview.key)
        for overview in confirmed:
            assert overview.person_id is not None
            group = group_by_key[overview.key]
            if any(track.embedding is None for track in group):
                continue
            centre = centroid([track.embedding for track in group])
            if centre is None:
                continue
            centroid_by_key[overview.key] = centre
            worst_impostor = -1.0
            for person_id, (_name, person_centre) in persons.items():
                if person_id == overview.person_id or person_centre is None:
                    continue
                score = cosine(centre, person_centre)
                if score is None:
                    continue
                impostors.append(score)
                worst_impostor = max(worst_impostor, score)
            impostor_max_by_key[overview.key] = worst_impostor
            representative = self._representative(group)
            rep_embedding = representative.embedding
            remaining = []
            for row in await prints.list_for_person(overview.person_id):
                sim = cosine(row.embedding, rep_embedding)
                if sim is not None and sim >= 0.999:
                    continue
                remaining.append(row)
            if remaining:
                # Score each remaining print against its own source cluster
                # (the confirmed cluster whose representative it derives
                # from), so every genuine key stays a two-cluster pair.
                # Prints from no cluster here (other episodes) form one
                # external bucket keyed by their ids.
                by_source: dict[str, list[Faceprint]] = {}
                for row in remaining:
                    source_key: str | None = None
                    for other_key in person_clusters[overview.person_id]:
                        other_rep = self._representative(
                            group_by_key[other_key]
                        ).embedding
                        other_sim = cosine(row.embedding, other_rep)
                        if other_sim is not None and other_sim >= 0.999:
                            source_key = other_key
                            break
                    by_source.setdefault(source_key or "external", []).append(row)
                for source_key, source_rows in sorted(by_source.items()):
                    own_centre = centroid([list(r.embedding) for r in source_rows])
                    own = cosine(centre, own_centre)
                    if own is None:
                        continue
                    pair_key: tuple[str, ...]
                    if source_key == "external":
                        pair_key = (
                            overview.key,
                            "prints:"
                            + ",".join(sorted(str(r.id) for r in source_rows)),
                        )
                    else:
                        pair_key = tuple(sorted((overview.key, source_key)))
                    record_pair(pair_key, own, own - worst_impostor, prefer=False)
        for keys in person_clusters.values():
            for index, left in enumerate(keys):
                for right in keys[index + 1 :]:
                    if left not in centroid_by_key or right not in centroid_by_key:
                        continue
                    pair = cosine(centroid_by_key[left], centroid_by_key[right])
                    if pair is None:
                        continue
                    pair_margin = pair - max(
                        impostor_max_by_key.get(left, -1.0),
                        impostor_max_by_key.get(right, -1.0),
                    )
                    record_pair(
                        tuple(sorted((left, right))), pair, pair_margin, prefer=True
                    )
        genuine_keys = sorted(genuine_by_pair)
        genuine = [genuine_by_pair[key] for key in genuine_keys]
        genuine_margins = [margin_by_pair[key] for key in genuine_keys]
        try:
            floor, margin = fit_floor_margin(genuine, impostors, genuine_margins)
        except ValueError as exc:
            raise InvalidOperationError(str(exc)) from exc
        precision, recall, separable = precision_recall_at_gate(
            genuine, genuine_margins, impostors, floor, margin
        )
        # An overlapping fit must never enable auto-assign: inseparable
        # fits store enabled=False explicitly. Separable fits preserve
        # any existing kill-switch flag (None = preserve, see recorder).
        enabled_arg: bool | None = None if separable else False
        calibration: dict[str, Any] = {
            "method": "midpoint fit on distinct genuine cluster pairs vs impostor centroid cosines",
            "episode_id": str(episode_id),
            "genuine_n": genuine_raw_n,
            "genuine_distinct_n": len(genuine),
            "impostor_n": len(impostors),
            "genuine_min": round(min(genuine), 4) if genuine else None,
            "impostor_max": round(max(impostors), 4) if impostors else None,
            "genuine_margin_min": round(min(genuine_margins), 4)
            if genuine_margins
            else None,
            "fit_precision": round(precision, 4),
            "fit_recall": round(recall, 4),
            "separable": separable,
            "preliminary": True,
            "operator_labelled_only": True,
            "auto_clusters_excluded_n": auto_excluded_n,
            "caveat": "preliminary same-episode fit; precision unmeasured "
            "until an independent golden check",
        }
        async with self._uow.transaction():
            model = await record_auto_assign_calibration(
                self._uow,
                floor=floor,
                margin=margin,
                enabled=enabled_arg,
                calibration=calibration,
            )
        stored = model.metrics.get("thresholds")
        stored_enabled = stored.get("auto_assign_enabled") if isinstance(stored, dict) else None
        return AutoAssignFit(
            floor=floor,
            margin=margin,
            model_id=model.id,
            genuine_n=genuine_raw_n,
            genuine_distinct_n=len(genuine),
            impostor_n=len(impostors),
            genuine_min=min(genuine) if genuine else None,
            impostor_max=max(impostors) if impostors else None,
            genuine_margin_min=min(genuine_margins) if genuine_margins else None,
            fit_precision=precision,
            fit_recall=recall,
            separable=separable,
            enabled=stored_enabled if isinstance(stored_enabled, bool) else False,
        )
    async def auto_assign_faces(self, episode_id: UUID) -> AutoAssignRun:
        """Score every unassigned cluster and assign at the fitted bar.

        The embedding centroid score and margin gate the decision (see
        :mod:`app.services.face_scoring`); mic lift and ASD votes only
        lower the effective floor within the boost cap. Passing clusters
        get confirmed ``face_identity_match`` rows and a ``face_confirm``
        audit event carrying the full provenance payload (score, margin,
        runner-up, boosts, corroboration). No faceprint is synced from an
        auto-assignment: enrolment stays an operator act, so a wrong auto
        match cannot pollute a centroid. With the per-model kill switch
        off, nothing is written and every passing cluster reports
        ``suggest_only``. Revocation is the ordinary manual withdraw in
        the same review UI.
        """

        assignments = self._uow.repo(FaceIdentityMatchRepository)
        try:
            async with self._uow.transaction():
                episode = await self._lock_episode(episode_id)
                grouping = await self._face_grouping(episode)
                gate = await resolve_auto_assign_thresholds(self._uow, None)
                persons = await self._enrolled_centroids(episode.show_id)
                turns = await self._uow.repo(
                    SpeakerTurnRepository
                ).list_for_episode(episode_id)
                mic_by_person = await self._mic_cluster_by_person(episode_id)
                turn_tuples = [
                    (
                        turn.cluster,
                        turn.face_track_id,
                        float(cast(Any, turn.asd_score))
                        if turn.asd_score is not None
                        else None,
                    )
                    for turn in turns
                ]
                intervals_by_mic: dict[str, list[tuple[float, float]]] = defaultdict(
                    list
                )
                for turn in turns:
                    intervals_by_mic[turn.cluster].append(
                        (float(cast(Any, turn.start_s)), float(cast(Any, turn.end_s)))
                    )
                all_tracks = [
                    track for _key, group in grouping.groups for track in group
                ]
                baseline = _samples_by_camera(all_tracks)
                results: list[AutoAssignResultRow] = []
                for key, group in grouping.groups:
                    overview = self._cluster_overview(grouping, group)
                    if overview.mixed:
                        results.append(
                            AutoAssignResultRow(
                                cluster_key=key,
                                route="skipped_mixed",
                                reason="cluster tracks point at different people",
                            )
                        )
                        continue
                    if overview.person_id is not None:
                        results.append(
                            AutoAssignResultRow(
                                cluster_key=key,
                                route="skipped_assigned",
                                person_id=overview.person_id,
                                person_name=overview.person_name,
                                reason="cluster already assigned",
                            )
                        )
                        continue
                    if not persons:
                        results.append(
                            AutoAssignResultRow(
                                cluster_key=key,
                                route="unscored",
                                reason="no enrolled faceprints for this show",
                            )
                        )
                        continue
                    if any(track.embedding is None for track in group):
                        results.append(
                            AutoAssignResultRow(
                                cluster_key=key,
                                route="unscored",
                                reason="cluster embedding not ready; run embed_faces",
                            )
                        )
                        continue
                    centre = centroid([track.embedding for track in group])
                    ranked = rank_persons(centre, persons)
                    if centre is None or not ranked:
                        results.append(
                            AutoAssignResultRow(
                                cluster_key=key,
                                route="unscored",
                                reason="cluster embedding not ready; run embed_faces",
                            )
                        )
                        continue
                    best = ranked[0]
                    runner = ranked[1] if len(ranked) > 1 else None
                    margin = 1.0 if runner is None else best.score - runner.score
                    mic_cluster = mic_by_person.get(best.person_id)
                    lift: float | None = None
                    if mic_cluster is not None:
                        lift = mic_lift(
                            _samples_by_camera(group),
                            baseline,
                            intervals_by_mic.get(mic_cluster, []),
                        )
                    votes, _linked, asd_available = asd_vote_counts(
                        turn_tuples, {track.id for track in group}, mic_cluster
                    )
                    mic_boost, asd_boost, total_boost = corroboration_boosts(
                        lift, votes
                    )
                    effective_floor = gate.floor - total_boost
                    base = AutoAssignResultRow(
                        cluster_key=key,
                        route="queued",
                        person_id=best.person_id,
                        person_name=best.person_name,
                        score=round(best.score, 4),
                        margin=round(margin, 4),
                        runner_up_person_id=runner.person_id if runner else None,
                        runner_up_person_name=runner.person_name if runner else None,
                        runner_up_score=round(runner.score, 4) if runner else None,
                        mic_lift=round(lift, 4) if lift is not None else None,
                        asd_votes=votes,
                        asd_available=asd_available,
                        effective_floor=round(effective_floor, 4),
                    )
                    if not decide(best.score, margin, gate.floor, gate.margin, total_boost):
                        if best.score < effective_floor:
                            reason = (
                                f"score {best.score:.3f} below effective floor "
                                f"{effective_floor:.3f} (fitted floor {gate.floor:.3f})"
                            )
                        else:
                            reason = (
                                f"margin {margin:.3f} below bar {gate.margin:.3f}"
                            )
                        results.append(replace(base, reason=reason))
                        continue
                    if not gate.enabled:
                        results.append(
                            replace(
                                base,
                                route="suggest_only",
                                reason="auto-assign disabled on the face model; "
                                "suggestion only",
                            )
                        )
                        continue
                    before = {
                        str(track.id): _face_assignment_snapshot(
                            grouping.assignments.get(track.id)
                        )
                        for track in group
                    }
                    for track in group:
                        row = grouping.assignments.get(track.id)
                        if row is None:
                            row = await assignments.add(
                                FaceIdentityMatch(
                                    episode_id=episode_id, face_track_id=track.id
                                )
                            )
                            grouping.assignments[track.id] = row
                        row.person_id = best.person_id
                        row.confirmed = True
                    await self._uow.session.flush()
                    await self._record_event(
                        episode_id=episode_id,
                        cluster=key,
                        action="face_confirm",
                        person_id=best.person_id,
                        face_track_id=self._representative(group).id,
                        payload={
                            "before": before,
                            "after": {
                                "person_id": str(best.person_id),
                                "confirmed": True,
                            },
                            "provenance": "auto",
                            "score": round(best.score, 4),
                            "margin": round(margin, 4),
                            "runner_up_person_id": str(runner.person_id)
                            if runner
                            else None,
                            "runner_up_person_name": runner.person_name
                            if runner
                            else None,
                            "runner_up_score": round(runner.score, 4) if runner else None,
                            "face_floor": gate.floor,
                            "face_margin": gate.margin,
                            "effective_floor": round(effective_floor, 4),
                            "mic_lift": round(lift, 4) if lift is not None else None,
                            "mic_boost": round(mic_boost, 4),
                            "asd_votes": votes,
                            "asd_available": asd_available,
                            "asd_boost": round(asd_boost, 4),
                            "asd_floor": ASD_CORROBORATION_FLOOR,
                            "threshold_source": gate.source,
                        },
                    )
                    results.append(
                        replace(
                            base,
                            route="auto_assigned",
                            reason="score and margin clear the fitted bar",
                        )
                    )
                refreshed = await self._face_grouping(episode)
                await self._apply_derived_seats(episode, refreshed)
                result = AutoAssignRun(
                    enabled=gate.enabled,
                    floor=gate.floor,
                    margin=gate.margin,
                    threshold_source=gate.source,
                    results=tuple(results),
                )
        except DBAPIError as exc:
            if not _is_retryable(exc):
                raise
            raise ConflictError(
                "face clusters were updated concurrently; retry the operation"
            ) from exc

        if any(row.route == "auto_assigned" for row in result.results):
            await self._refresh_speaker_resolution(episode_id)
        return result

    def _desired_seats_from_grouping(
        self, grouping: _FaceGrouping
    ) -> dict[tuple[UUID, str], tuple[float, float, float, int]]:
        """Desired derived seats from one episode grouping's confirmed clusters."""

        samples: dict[tuple[UUID, str], list[tuple[float, float]]] = defaultdict(list)
        for _key, group in grouping.groups:
            overview = self._cluster_overview(grouping, group)
            if not overview.confirmed or overview.person_id is None:
                continue
            for track in group:
                row = grouping.track_rows[track.id]
                samples[(overview.person_id, track.source_key)].extend(
                    _detection_points(row)
                )
        desired: dict[tuple[UUID, str], tuple[float, float, float, int]] = {}
        for key, points in samples.items():
            if not points:
                continue
            cx = statistics.median(p[0] for p in points)
            cy = statistics.median(p[1] for p in points)
            within = sum(
                1 for px, py in points if math.hypot(px - cx, py - cy) <= 0.15
            ) / len(points)
            confidence = round(
                min(1.0, max(0.0, within * min(1.0, len(points) / 50.0))), 4
            )
            desired[key] = (float(cx), float(cy), float(confidence), len(points))
        return desired
    async def _all_show_episodes(self, show_id: UUID) -> list[Episode]:
        """Every episode of a show via bounded offset pagination.

        `EpisodeRepository.list_for_show` orders by (created_at desc,
        id desc) — a total order — so pages are stable. The loop is
        hard-capped and RAISES beyond the cap instead of silently
        truncating: a truncated union could delete seats another
        episode still derives. Duplicate ids across pages are dropped;
        a repository that keeps returning the same page stalls the
        offset and exits through the same loud cap, never an infinite
        loop. Other callers keep the repository default page size.
        """

        repo = self._uow.repo(EpisodeRepository)
        episodes: list[Episode] = []
        seen: set[UUID] = set()
        for _page in range(_SHOW_EPISODE_MAX_PAGES):
            batch = await repo.list_for_show(
                show_id, limit=_SHOW_EPISODE_PAGE_SIZE, offset=len(episodes)
            )
            for episode in batch:
                if episode.id not in seen:
                    seen.add(episode.id)
                    episodes.append(episode)
            if len(batch) < _SHOW_EPISODE_PAGE_SIZE:
                return episodes
        raise InvalidOperationError(
            f"show {show_id} exceeds the "
            f"{_SHOW_EPISODE_PAGE_SIZE * _SHOW_EPISODE_MAX_PAGES}-episode "
            "seat-cascade cap; refusing to reconcile seats against a "
            "truncated episode list"
        )

    async def _apply_derived_seats(
        self, episode: Episode, grouping: _FaceGrouping
    ) -> tuple[tuple[DerivedSeat, ...], tuple[DerivedSeatRemoved, ...]]:
        """Reconcile derived seats with confirmed assignments (lock held).

        Desired seats are the UNION over every episode of the show:
        the seat PK is (person, camera) with no episode dimension, so a
        seat must survive while ANY episode's current confirmed
        assignment still derives it (a per-episode desired set would
        delete other episodes' live seats on every cascade here). Cost
        is accepted linear in show size: one grouping per episode per
        cascade. Locking note: the union read runs under the TRIGGER
        episode's lock only (a show-scoped lock would invert lock
        ordering against paths that lock the episode first, for a
        self-healing transient): a derivation committed by another
        episode after this snapshot can still be deleted here, but
        the next cascade re-derives it, and the error direction is a
        transiently missing seat (program fallback in the rough cut),
        never a seat persisting for a revoked assignment. Derived
        rows desired by no episode are deleted (revocation/
        reassignment cascade), desired derived rows are upserted, and
        manual rows are never touched: an operator adjustment
        survives both re-derivation and cascade, and wins over a
        derived seat for the same (person, camera). Callers own the
        transaction and episode lock.
        """

        seats_repo = self._uow.repo(SeatRepository)
        desired = self._desired_seats_from_grouping(grouping)
        episodes = await self._all_show_episodes(episode.show_id)
        for other in episodes:
            if other.id == episode.id:
                continue
            other_grouping = await self._face_grouping(other)
            for key, value in self._desired_seats_from_grouping(other_grouping).items():
                desired.setdefault(key, value)
        existing = {
            (seat.person_id, seat.camera_key): seat
            for seat in await seats_repo.list_for_show(episode.show_id)
        }
        written: list[DerivedSeat] = []
        removed: list[DerivedSeatRemoved] = []
        for (person_id, camera_key), seat in sorted(
            existing.items(), key=lambda item: (str(item[0][0]), item[0][1])
        ):
            if seat.origin == "manual":
                continue
            if (person_id, camera_key) not in desired:
                await seats_repo.delete(seat)
                removed.append(
                    DerivedSeatRemoved(
                        person_id=person_id,
                        person_name=grouping.people_names.get(person_id, ""),
                        camera_key=camera_key,
                    )
                )
        for (person_id, camera_key), (cx, cy, confidence, count) in sorted(
            desired.items(), key=lambda item: (str(item[0][0]), item[0][1])
        ):
            current = existing.get((person_id, camera_key))
            if current is not None and current.origin == "manual":
                continue
            if current is None:
                await seats_repo.add(
                    Seat(
                        person_id=person_id,
                        camera_key=camera_key,
                        cx=cx,
                        cy=cy,
                        confidence=confidence,
                        origin="derived",
                    )
                )
                created = True
            else:
                assert current is not None
                current.cx = cx
                current.cy = cy
                current.confidence = confidence
                created = False
            written.append(
                DerivedSeat(
                    person_id=person_id,
                    person_name=grouping.people_names.get(person_id, ""),
                    camera_key=camera_key,
                    cx=cx,
                    cy=cy,
                    confidence=confidence,
                    samples=count,
                    created=created,
                )
            )
        await self._uow.session.flush()
        written.sort(key=lambda s: (s.person_name, s.camera_key))
        removed.sort(key=lambda s: (s.person_name, s.camera_key))
        return tuple(written), tuple(removed)

    async def derive_seats(self, episode_id: UUID) -> DeriveSeatsResult:
        """Reconcile one seat per (person, camera) from confirmed clusters.

        Centres are medians over pooled per-detection face-box centres of
        the person's confirmed clusters on that camera (falling back to
        the representative track centre when a track carries no
        detections), so a sparse stray track cannot drag a seat. Confidence
        is the fraction of pooled detections within 0.15 (normalised) of
        the median, scaled by coverage ``min(1, n/50)``. Derived seats
        whose source assignments changed or disappeared are deleted;
        manual seats are never deleted or overwritten. Derivation is
        idempotent and is the write path that replaces the unreachable
        manual seat creation. The same reconciliation runs inside the
        assignment write paths (stamp/withdraw/enrol/auto-assign/
        exclude), so a revoked assignment's derived seat does not linger
        for the rough-cut builder to read.
        """

        try:
            async with self._uow.transaction():
                episode = await self._lock_episode(episode_id)
                grouping = await self._face_grouping(episode)
                seats, removed = await self._apply_derived_seats(episode, grouping)
                return DeriveSeatsResult(seats=seats, removed=removed)
        except DBAPIError as exc:
            if not _is_retryable(exc):
                raise
            raise ConflictError(
                "face clusters were updated concurrently; retry the operation"
            ) from exc
    async def merge_face_clusters(
        self, episode_id: UUID, from_key: str, into_key: str
    ) -> FaceClusterOverview:
        """Must-link two face clusters (grouping only; assignments unchanged).

        Refused when the clusters are hard cannot-linked (tracks of one
        source detected in the same frame): an operator merge cannot make
        two co-visible faces one identity.
        """

        source_key = from_key.strip()
        target_key = into_key.strip()
        if not source_key or not target_key:
            raise InvalidOperationError("both face clusters are required")
        if source_key == target_key:
            raise InvalidOperationError("choose two different face clusters")
        try:
            async with self._uow.transaction():
                episode = await self._lock_episode(episode_id)
                grouping = await self._face_grouping(episode)
                source_group = self._group_by_key(grouping, source_key)
                target_group = self._group_by_key(grouping, target_key)
                if any(
                    cannot_link(left, right)
                    for left in source_group
                    for right in target_group
                ):
                    raise InvalidOperationError(
                        "these face clusters share a frame; they cannot be one face"
                    )
                label = next(
                    (
                        track.operator_cluster
                        for track in target_group
                        if track.operator_cluster
                    ),
                    f"op-{uuid4().hex[:12]}",
                )
                for track in (*source_group, *target_group):
                    grouping.track_rows[track.id].operator_cluster = label
                await self._uow.session.flush()
                await self._record_event(
                    episode_id=episode_id,
                    cluster=target_key,
                    action="face_merge",
                    face_track_id=self._representative(target_group).id,
                    from_cluster=source_key,
                    payload={
                        "track_ids": [
                            str(track.id)
                            for track in (*source_group, *target_group)
                        ]
                    },
                )
                refreshed = await self._face_grouping(episode)
                merged = self._group_containing(
                    refreshed, self._representative(target_group).id
                )
                result = self._cluster_overview(refreshed, merged)
        except DBAPIError as exc:
            if not _is_retryable(exc):
                raise
            raise ConflictError(
                "the face clusters were updated concurrently; retry the operation"
            ) from exc

        await self._refresh_speaker_resolution(episode_id)
        return result

    async def split_face_cluster(
        self, episode_id: UUID, cluster_key: str, track_ids: list[UUID]
    ) -> FaceClusterOverview:
        """Split selected tracks out of a face cluster into their own group.

        Both sides receive fresh operator labels, so the split persists as a
        cannot-link between them across re-clusterings.
        """

        key = cluster_key.strip()
        if not key:
            raise InvalidOperationError("face cluster key must not be empty")
        ordered = list(dict.fromkeys(track_ids))
        if not ordered:
            raise InvalidOperationError("choose at least one track to split out")
        try:
            async with self._uow.transaction():
                episode = await self._lock_episode(episode_id)
                grouping = await self._face_grouping(episode)
                group = self._group_by_key(grouping, key)
                group_ids = {track.id for track in group}
                if not set(ordered) < group_ids:
                    raise InvalidOperationError(
                        "choose a proper subset of the cluster's tracks to split out"
                    )
                subset_label = f"op-{uuid4().hex[:12]}"
                remainder_label = f"op-{uuid4().hex[:12]}"
                for track in group:
                    grouping.track_rows[track.id].operator_cluster = (
                        subset_label if track.id in set(ordered) else remainder_label
                    )
                await self._uow.session.flush()
                await self._record_event(
                    episode_id=episode_id,
                    cluster=key,
                    action="face_split",
                    face_track_id=ordered[0],
                    payload={"track_ids": [str(track_id) for track_id in ordered]},
                )
                refreshed = await self._face_grouping(episode)
                subset = self._group_containing(refreshed, ordered[0])
                result = self._cluster_overview(refreshed, subset)
        except DBAPIError as exc:
            if not _is_retryable(exc):
                raise
            raise ConflictError(
                "the face cluster was updated concurrently; retry the operation"
            ) from exc

        await self._refresh_speaker_resolution(episode_id)
        return result

    async def set_face_track_excluded(
        self, episode_id: UUID, face_track_id: UUID, excluded: bool
    ) -> FaceClustersOverview:
        """Exclude (phantom) or re-include one face track in this episode."""

        try:
            async with self._uow.transaction():
                episode = await self._lock_episode(episode_id)
                track = await self._uow.repository(FaceTrack).require(face_track_id)
                if track.episode_id != episode_id:
                    raise InvalidOperationError(
                        "the face track belongs to a different episode"
                    )
                track.excluded = bool(excluded)
                if excluded:
                    row = await self._uow.repo(
                        FaceIdentityMatchRepository
                    ).for_track(face_track_id)
                    if row is not None:
                        await self._uow.session.delete(row)
                await self._uow.session.flush()
                await self._record_event(
                    episode_id=episode_id,
                    cluster=track.cluster,
                    action="face_exclude" if excluded else "face_include",
                    face_track_id=track.id,
                    payload={},
                )
                grouping = await self._face_grouping(episode)
                await self._apply_derived_seats(episode, grouping)
                result = self._face_overview(grouping)
        except DBAPIError as exc:
            if not _is_retryable(exc):
                raise
            raise ConflictError(
                "the face track was updated concurrently; retry the operation"
            ) from exc

        await self._refresh_speaker_resolution(episode_id)
        return result

    def _group_by_key(
        self, grouping: _FaceGrouping, key: str
    ) -> tuple[FaceClusterTrack, ...]:
        for group_key, group in grouping.groups:
            if group_key == key:
                return group
        raise InvalidOperationError(f"face cluster {key!r} does not exist")

    @staticmethod
    def _group_containing(
        grouping: _FaceGrouping, track_id: UUID
    ) -> tuple[FaceClusterTrack, ...]:
        for _key, group in grouping.groups:
            if any(track.id == track_id for track in group):
                return group
        raise InvalidOperationError("face track is not in any face cluster")

    @staticmethod
    def _representative(group: tuple[FaceClusterTrack, ...]) -> FaceClusterTrack:
        return sorted(group, key=lambda track: (-track.quality, str(track.id)))[0]

    def _cluster_overview(
        self,
        grouping: _FaceGrouping,
        group: tuple[FaceClusterTrack, ...],
    ) -> FaceClusterOverview:
        key = next(
            group_key for group_key, members in grouping.groups if members is group
        )
        person_ids = {
            grouping.assignments[track.id].person_id
            for track in group
            if track.id in grouping.assignments
            and grouping.assignments[track.id].person_id is not None
        }
        unanimous = len(person_ids) == 1
        person_id = next(iter(person_ids)) if unanimous else None
        confirmed = bool(
            unanimous
            and all(
                track.id in grouping.assignments
                and grouping.assignments[track.id].person_id == person_id
                and grouping.assignments[track.id].confirmed
                for track in group
            )
        )
        info = grouping.auto_info.get(key)
        shown = info if info is not None and info.person_id == person_id else None
        return FaceClusterOverview(
            key=key,
            track_ids=tuple(track.id for track in group),
            representative_track_id=self._representative(group).id,
            person_id=person_id,
            person_name=grouping.people_names.get(person_id) if person_id else None,
            confirmed=confirmed,
            mixed=bool(person_ids) and (
                len(person_ids) > 1
                or any(
                    track.id not in grouping.assignments
                    or grouping.assignments[track.id].person_id != person_id
                    for track in group
                )
            ),
            embedding_ready=all(track.embedding is not None for track in group),
            source_keys=tuple(sorted({track.source_key for track in group})),
            assignment_method=shown.method if shown else None,
            auto_score=shown.score if shown else None,
            auto_margin=shown.margin if shown else None,
            mic_lift=shown.mic_lift if shown else None,
            asd_votes=shown.asd_votes if shown else None,
        )

    def _face_overview(self, grouping: _FaceGrouping) -> FaceClustersOverview:
        return FaceClustersOverview(
            clusters=tuple(
                self._cluster_overview(grouping, group)
                for _key, group in grouping.groups
            ),
            suggestions=grouping.suggestions,
            conflicts=grouping.conflicts,
            excluded_track_ids=grouping.excluded_track_ids,
        )

    async def _face_grouping(self, episode: Episode) -> _FaceGrouping:
        tracks = await self._uow.repo(FaceTrackRepository).list_for_episode(
            episode.id
        )
        sources = await self._uow.repo(SourceRepository).list_for_episode(episode.id)
        source_by_id = {source.id: source for source in sources}
        assignment_rows = await self._uow.repo(
            FaceIdentityMatchRepository
        ).list_for_episode(episode.id)
        seats = await self._uow.repo(SeatRepository).list_for_show(episode.show_id)
        turns = await self._uow.repo(SpeakerTurnRepository).list_for_episode(
            episode.id
        )
        floor, margin, _source = await resolve_face_thresholds(self._uow, None)
        # Precision policy (research: SFace day-one values): the min-pair
        # guard reuses the resolved floor; the average-linkage bar sits a
        # fixed step above it (0.65 floor -> 0.80 avg). Operator merges and
        # below-bar suggestions carry the rest; nothing here is calibrated.
        t_min = float(floor)
        t_avg = min(0.95, t_min + 0.15)

        cluster_tracks: list[FaceClusterTrack] = []
        for track in tracks:
            embedding: tuple[float, ...] | None = None
            if track.embedding is not None and face_provenance_accepted(
                track.embedding_model,
                settings.face_embed_backend,
                track.embedding_dim,
            ):
                embedding = tuple(float(value) for value in track.embedding)
            timestamps: set[float] = set()
            for detection in track.detections or []:
                if isinstance(detection, dict):
                    ts = detection.get("ts")
                    if isinstance(ts, (int, float)) and not isinstance(ts, bool):
                        timestamps.add(round(float(ts), 3))
            source = source_by_id.get(track.source_id)
            cluster_tracks.append(
                FaceClusterTrack(
                    id=track.id,
                    source_id=track.source_id,
                    source_key=source.key if source is not None else "Unknown camera",
                    start_s=float(track.start_s),
                    end_s=float(track.end_s),
                    cx=float(track.cx),
                    cy=float(track.cy),
                    quality=float(track.quality),
                    embedding=embedding,
                    timestamps=frozenset(timestamps),
                    operator_cluster=track.operator_cluster,
                )
            )

        active = [
            item
            for item in cluster_tracks
            if not next(
                track.excluded for track in tracks if track.id == item.id
            )
        ]
        clustering = compute_face_clusters(
            active, t_avg=t_avg, t_min=t_min, margin=float(margin)
        )
        groups = tuple(
            (f"fc{index}", group)
            for index, group in enumerate(clustering.groups, start=1)
        )

        assignments = {row.face_track_id: row for row in assignment_rows}
        person_ids = {row.person_id for row in assignment_rows if row.person_id}
        person_ids.update(seat.person_id for seat in seats)
        people_names = {
            person.id: person.name
            for person in await self._uow.repo(PersonRepository).list_by_ids(
                person_ids
            )
        }
        suggestions = self._face_suggestions(
            groups, seats, turns, people_names, t_min=t_min
        )
        events = await self._uow.repo(MatchEventRepository).list_for_episode(episode.id)
        auto_info: dict[str, FaceAutoInfo] = {}
        for event in events:
            if event.action in ("face_merge", "face_split"):
                # Keys are positional: a regrouping renumbers clusters, so
                # provenance recorded under the old keys must not attach.
                auto_info.pop(event.cluster, None)
                if event.from_cluster:
                    auto_info.pop(event.from_cluster, None)
                continue
            if event.action not in ("face_confirm", "face_assign"):
                continue
            payload = event.payload or {}
            if payload.get("provenance") == "auto":
                auto_info[event.cluster] = FaceAutoInfo(
                    person_id=event.person_id,
                    method="auto",
                    score=_float_or_none(payload.get("score")),
                    margin=_float_or_none(payload.get("margin")),
                    mic_lift=_float_or_none(payload.get("mic_lift")),
                    asd_votes=_int_or_none(payload.get("asd_votes")),
                )
            elif payload.get("enrol_exemplar"):
                auto_info[event.cluster] = FaceAutoInfo(
                    person_id=event.person_id, method="enrol"
                )
            else:
                # A manual stamp/withdraw supersedes any earlier provenance.
                auto_info.pop(event.cluster, None)
        return _FaceGrouping(
            groups=groups,
            track_rows={track.id: track for track in tracks},
            assignments=assignments,
            people_names=people_names,
            conflicts=clustering.conflicts,
            excluded_track_ids=tuple(
                track.id for track in tracks if track.excluded
            ),
            suggestions=suggestions,
            auto_info=auto_info,
        )

    def _face_suggestions(
        self,
        groups: tuple[tuple[str, tuple[FaceClusterTrack, ...]], ...],
        seats: list[Seat],
        turns: list[SpeakerTurn],
        people_names: dict[UUID, str],
        *,
        t_min: float,
    ) -> tuple[FaceClusterSuggestion, ...]:
        """Below-bar merge suggestions with their evidence as reasons."""

        backend = settings.face_embed_backend or "sface"
        band = 0.36 if backend == "sface" else t_min

        seats_by_camera: dict[str, list[Seat]] = defaultdict(list)
        for seat in seats:
            seats_by_camera[seat.camera_key].append(seat)

        def seat_person(track: FaceClusterTrack) -> UUID | None:
            best_person: UUID | None = None
            best_distance = 0.15
            for seat in seats_by_camera.get(track.source_key, []):
                distance = math.hypot(
                    track.cx - float(seat.cx), track.cy - float(seat.cy)
                )
                if distance < best_distance:
                    best_distance = distance
                    best_person = seat.person_id
            return best_person

        def majority_person(
            group: tuple[FaceClusterTrack, ...],
        ) -> UUID | None:
            votes = Counter(
                person
                for track in group
                if (person := seat_person(track)) is not None
            )
            if not votes:
                return None
            ranked = votes.most_common()
            if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
                return None
            return ranked[0][0]

        mic_seconds: dict[UUID, dict[str, float]] = defaultdict(dict)
        for turn in turns:
            if turn.face_track_id is None or not turn.cluster.startswith("mic:"):
                continue
            if turn.asd_score is None or float(turn.asd_score) < settings.asd_floor:
                continue
            duration = max(
                0.0,
                float(cast(Any, turn.end_s)) - float(cast(Any, turn.start_s)),
            )
            per_mic = mic_seconds[turn.face_track_id]
            mic_key = turn.cluster.removeprefix("mic:")
            per_mic[mic_key] = per_mic.get(mic_key, 0.0) + duration

        def mic_claimant(
            group: tuple[FaceClusterTrack, ...],
        ) -> str | None:
            totals: Counter[str] = Counter()
            for track in group:
                totals.update(mic_seconds.get(track.id, {}))
            total = sum(totals.values())
            if total < 5.0 or not totals:
                return None
            mic, seconds = totals.most_common(1)[0]
            return mic if seconds >= 0.6 * total else None

        suggestions: list[FaceClusterSuggestion] = []
        for left_index, (left_key, left) in enumerate(groups):
            for right_key, right in groups[left_index + 1 :]:
                if any(cannot_link(a, b) for a in left for b in right):
                    continue
                left_labels = {
                    t.operator_cluster for t in left if t.operator_cluster
                }
                right_labels = {
                    t.operator_cluster for t in right if t.operator_cluster
                }
                if (
                    left_labels
                    and right_labels
                    and left_labels.isdisjoint(right_labels)
                ):
                    continue
                scores = pair_scores(left, right)
                avg_cos = scores[0] if scores else None
                min_cos = scores[1] if scores else None
                reasons: list[str] = []
                if avg_cos is not None and avg_cos >= band:
                    reasons.append(f"Embedding similarity {avg_cos:.2f}")
                left_seat = majority_person(left)
                if left_seat is not None and left_seat == majority_person(right):
                    reasons.append(
                        f"Same seat ({people_names.get(left_seat, 'enrolled person')})"
                    )
                left_mic = mic_claimant(left)
                if left_mic is not None and left_mic == mic_claimant(right):
                    reasons.append(f"Both speaking on the {left_mic} mic")
                if reasons:
                    suggestions.append(
                        FaceClusterSuggestion(
                            left_key=left_key,
                            right_key=right_key,
                            avg_cos=avg_cos,
                            min_cos=min_cos,
                            reasons=tuple(reasons),
                        )
                    )
        suggestions.sort(
            key=lambda item: (
                -(item.avg_cos if item.avg_cos is not None else -1.0),
                item.left_key,
                item.right_key,
            )
        )
        return tuple(suggestions)

    # ------------------------------------------------------------------ enrollment

    async def enroll(
        self,
        person_id: UUID,
        episode_id: UUID,
        cluster: str,
        *,
        progress: Progress | None = None,
    ) -> Voiceprint:
        """Store one unit-normalised voiceprint for ``(person, episode)``.

        The M3c ``analysis/voiceprints.json`` is the source; a missing file, an
        absent cluster or a bad vector is a 422 that names ``embed_voices``.
        The sample-per-episode rule replaces the person's previous row from the
        same episode.
        """

        report = progress or _noop_progress
        episode = await self.require_episode(episode_id)
        person = await self._uow.repository(Person).require(person_id)
        if person.show_id != episode.show_id:
            raise InvalidOperationError("the person belongs to a different show")

        name = cluster.strip()
        if not name:
            raise InvalidOperationError("cluster must not be empty")
        await self._require_known_cluster(episode_id, name)

        entries = await self._voiceprint_entries(episode_id)
        entry = next(
            (item for item in entries if item.get("cluster") == name), None
        )
        if entry is None:
            raise InvalidOperationError(
                f"no voiceprint for cluster {name!r}; run embed_voices first"
            )

        expected_dim = expected_embedding_dimension("voice")
        dimension = entry.get("dim")
        if not isinstance(dimension, int) or dimension != expected_dim:
            raise InvalidOperationError(
                f"voiceprint for cluster {name!r} has dimension {dimension!r}, "
                f"expected {expected_dim}; re-run embed_voices"
            )

        model = entry.get("model")
        if not isinstance(model, str) or model != settings.voice_backend:
            raise InvalidOperationError(
                f"voiceprint for cluster {name!r} was made by {model!r}, not "
                f"the configured voice backend {settings.voice_backend!r}; "
                "re-run embed_voices"
            )

        vector = _normalised_vector(entry.get("vector"), name)
        if len(vector) != expected_dim:
            raise InvalidOperationError(
                f"voiceprint for cluster {name!r} has {len(vector)} dimensions, "
                f"expected {expected_dim}; re-run embed_voices"
            )
        quality = _quality(entry.get("quality"))

        await report(0.5, f"storing voiceprint for {name}")
        voiceprints = self._uow.repo(VoiceprintRepository)
        async with self._uow.transaction():
            await voiceprints.delete_for_episode(person.id, episode.id)
            row = await voiceprints.add(
                Voiceprint(
                    person_id=person.id,
                    model=model,
                    embedding=vector,
                    quality=quality,
                    episode_id=episode.id,
                )
            )
        await report(1.0, "voiceprint enrolled")
        return row

    # ------------------------------------------------------------------ export

    async def export_labels(
        self, episode_id: UUID, *, progress: Progress | None = None
    ) -> LabelExportResult:
        """Coordinate the label export; :class:`LabelService` owns the files.

        Clearance is re-checked here, at execution time, because the queue is
        asynchronous: a withdrawal, unconfirm, merge or person deletion between
        enqueue and execution must not export stale or invalid labels.
        """

        await self.require_cleared(episode_id)
        service = LabelService(self._uow, store=self._store)
        return await service.export(episode_id, progress=progress)

    # ------------------------------------------------------------------ helpers

    async def _lock_episode(self, episode_id: UUID) -> Episode:
        """Take the per-episode write lock before reading match rows."""

        return await self._uow.repo(EpisodeRepository).lock(episode_id)

    async def _carryover_template(self, episode: Episode) -> Episode | None:
        """The latest earlier episode of this show by creation order, if any.

        Ordering is ``(created_at, id)`` -- the rollup order -- so episodes
        stamped inside one transaction still have a deterministic predecessor.
        The episode itself is excluded: a template is always a prior episode.
        """

        episodes = await self._uow.repo(EpisodeRepository).list_all_for_rollup(
            episode.show_id
        )
        own_key = (episode.created_at, episode.id)
        priors = [item for item in episodes if (item.created_at, item.id) < own_key]
        return priors[-1] if priors else None

    async def _sync_faceprint(
        self, *, person_id: UUID, episode_id: UUID, track: FaceTrack
    ) -> Faceprint | None:
        """Keep one face sample per ``(person, model, episode)``.

        A stored sample at cosine similarity >= ``FACE_PRINT_DEDUPE_COSINE`` is
        the same face: it is updated only when the new quality is strictly
        higher, otherwise left untouched. With no such sample the vector is
        appended. Faceprints are internal and never exported.

        Provenance gate (mirrors ``IdentityService`` via
        :func:`app.services.identity.face_provenance_accepted`): a track
        whose stored ``embedding_model`` is set and differs from the
        configured backend, a legacy ``None`` model while the configured
        backend is not ``sface``, or a set ``embedding_dim`` that differs
        from the configured backend's raw width is never enrolled. Skipping
        is logged with the track id only; confirmation itself still stands.
        """

        if not face_provenance_accepted(
            track.embedding_model,
            settings.face_embed_backend,
            getattr(track, "embedding_dim", None),
        ):
            logger.warning(
                "not storing a faceprint for track %s: embedding provenance mismatch",
                track.id,
            )
            return None
        model = str(settings.face_embed_backend or "arcface")
        vector = np.asarray(track.embedding, dtype=np.float32)
        norm = float(np.linalg.norm(vector))
        if norm == 0.0:
            # A broken model artifact must not block a human confirmation.
            logger.warning(
                "not storing a faceprint for track %s: zero embedding", track.id
            )
            return None
        vector = vector / norm
        quality = float(track.quality)

        faceprints = self._uow.repo(FaceprintRepository)
        best: Faceprint | None = None
        best_similarity = -1.0
        for row in await faceprints.list_for_scope(person_id, model, episode_id):
            candidate = np.asarray(row.embedding, dtype=np.float32)
            candidate_norm = float(np.linalg.norm(candidate))
            similarity = (
                float(np.dot(vector, candidate)) / candidate_norm
                if candidate_norm > 0.0
                else 0.0
            )
            if similarity > best_similarity:
                best = row
                best_similarity = similarity
        if best is not None and best_similarity >= FACE_PRINT_DEDUPE_COSINE:
            if quality > float(best.quality):
                best.embedding = vector.tolist()
                best.quality = quality
            return best
        return await faceprints.add(
            Faceprint(
                person_id=person_id,
                model=model,
                embedding=vector.tolist(),
                quality=quality,
                episode_id=episode_id,
            )
        )

    async def _record_event(
        self,
        *,
        episode_id: UUID,
        cluster: str,
        action: str,
        person_id: UUID | None = None,
        face_track_id: UUID | None = None,
        from_cluster: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> MatchEvent:
        """Append one audit row in the caller's transaction.

        The payload only carries ids, cluster names, booleans, scores and moved
        turn ids: never embeddings, voiceprints or face images.
        """

        return await self._uow.repo(MatchEventRepository).add(
            MatchEvent(
                episode_id=episode_id,
                cluster=cluster,
                action=action,
                person_id=person_id,
                face_track_id=face_track_id,
                from_cluster=from_cluster,
                payload=payload or {},
            )
        )

    async def _require_known_cluster(self, episode_id: UUID, cluster: str) -> None:
        turns = await self._uow.repo(SpeakerTurnRepository).list_for_episode(
            episode_id
        )
        matches = await self._uow.repo(PersonMatchRepository).list_for_episode(
            episode_id
        )
        known = {turn.cluster for turn in turns}
        known.update(match.cluster for match in matches)
        if cluster not in known:
            raise InvalidOperationError(
                f"cluster {cluster!r} has no speaker turns in this episode"
            )

    async def _voiceprint_entries(self, episode_id: UUID) -> list[dict[str, Any]]:
        episode = await self.require_episode(episode_id)
        sources = await self._uow.repo(SourceRepository).list_for_episode(
            episode_id
        )
        prefix = await resolve_workspace_prefix(self._store, episode, sources)
        entries = await load_voiceprint_entries_from_store(self._store, prefix)
        if entries is None:
            raise InvalidOperationError(
                "analysis/voiceprints.json is missing; run embed_voices first"
            )
        return entries


def _face_assignment_snapshot(
    row: FaceIdentityMatch | None,
) -> dict[str, Any] | None:
    """A small, non-biometric snapshot of one face assignment row."""

    if row is None:
        return None
    return {
        "person_id": str(row.person_id) if row.person_id is not None else None,
        "confirmed": bool(row.confirmed),
    }


def _match_snapshot(match: PersonMatch | None) -> dict[str, Any] | None:
    """A small, non-biometric snapshot of one match row for the audit payload."""

    if match is None:
        return None
    return {
        "cluster": match.cluster,
        "person_id": str(match.person_id) if match.person_id is not None else None,
        "face_track_id": (
            str(match.face_track_id) if match.face_track_id is not None else None
        ),
        "score": float(match.score),
        "margin": float(match.margin),
        "method": match.method,
        "confirmed": bool(match.confirmed),
    }



def _normalise_mic_label(value: str) -> str:
    """Mirror the frontend mic-title normaliser: casefold, keep alphanumerics."""

    return "".join(char for char in value.casefold() if char.isalnum())


def _is_generic_mic_key(mic_key: str) -> bool:
    """True when a mic key names an audio slot rather than a speaker.

    Mirrors the bundle's generic-title filter (``app/media/bundle.py``) on
    the stored, slugified key, plus the ``audio<n>`` stream-index fallback
    itself: such a key follows the patched input, so a carry-over through
    it is a slot guess and never pre-checked.
    """

    lowered = mic_key.casefold()
    if re.fullmatch(r"audio\d+", lowered):
        return True
    if re.fullmatch(r"track[-_ ]?\d+", lowered):
        return True
    normalised = _normalise_mic_label(mic_key)
    if normalised in {
        "soundhandler",
        "audiohandler",
        "videohandler",
        "coremediaaudio",
        "coremediavideo",
        "mediahandler",
        "ffmpeg",
        "untitled",
        "audio",
        "sound",
        "video",
    }:
        return True
    if re.fullmatch(r"track\d+", normalised):
        return True
    return normalised.startswith("lavf")


def _container_basename(path: str | None) -> str | None:
    """The container file name a source path points at, separators aside."""

    if not path:
        return None
    cleaned = path.split("?", 1)[0].strip().rstrip("/")
    name = cleaned.replace("\\", "/").rsplit("/", 1)[-1]
    return name or None


def _carryover_title_person(
    mic_key: str,
    people: Sequence[Person],
    mics_by_person: dict[UUID, list[str]],
) -> Person | None:
    """The unique roster member the mic key names, mirroring the frontend.

    Server-side mirror of ``micPrefillPersonId``: a normalised match against
    person name, aliases and Mic track titles; zero or several matches --
    including one person matched through two labels counting once --
    propose nobody unless exactly one person matches.
    """

    needle = _normalise_mic_label(mic_key)
    if not needle:
        return None
    matches = [
        person
        for person in people
        if any(
            _normalise_mic_label(label) == needle
            for label in [
                person.name,
                *(person.aliases or []),
                *mics_by_person.get(person.id, []),
            ]
        )
    ]
    return matches[0] if len(matches) == 1 else None


def _carryover_tier(
    *,
    exact: Person | None,
    indexed: Person | None,
    title: Person | None,
    mic_key: str,
) -> tuple[CarryoverTier, Person | None, str]:
    """Classify one row's proposals; only ``agree`` may be pre-checked."""

    semantic = not _is_generic_mic_key(mic_key)
    if exact is not None and title is not None:
        if exact.id != title.id:
            return (
                "conflict",
                exact,
                f"Template names {exact.name} but the mic title names {title.name}.",
            )
        if semantic:
            return (
                "agree",
                exact,
                "Template episode and mic title agree on this semantic mic key.",
            )
        return (
            "slot_only",
            exact,
            "Generic mic key: this follows the audio slot, not a stable "
            "mic name, even though template and title agree.",
        )
    if exact is not None:
        if semantic:
            return (
                "template_only",
                exact,
                "Template episode confirms this mic key; the mic title names no one.",
            )
        return (
            "slot_only",
            exact,
            "Generic mic key: this follows the audio slot, not a stable mic name.",
        )
    if indexed is not None:
        if title is not None and title.id != indexed.id:
            return (
                "conflict",
                indexed,
                f"The same stream index named {indexed.name} in the template "
                f"episode, but the mic title names {title.name}.",
            )
        return (
            "slot_only",
            indexed,
            "No template match for this mic key; the same stream index was "
            "a different mic in the template episode.",
        )
    if title is not None:
        return (
            "title_only",
            title,
            f"Mic title names {title.name}; the template episode has no "
            "match for this mic.",
        )
    return (
        "none",
        None,
        "No template or title proposal for this mic.",
    )


_RETRYABLE_SQLSTATES = {"40P01", "40001"}


def _is_retryable(exc: DBAPIError) -> bool:
    """True for unique violations, deadlocks and serialization failures."""

    if isinstance(exc, IntegrityError):
        return True
    return getattr(exc.orig, "sqlstate", None) in _RETRYABLE_SQLSTATES


def _missing_evidence(row: MatchOverview) -> list[str]:
    """Why one cluster is not cleared for export, in a stable order."""

    missing: list[str] = []
    if row.match_id is None:
        missing.append("no match")
    elif not row.confirmed:
        missing.append("unconfirmed")
    if row.person_id is None:
        missing.append("no person")
    if not row.face:
        missing.append("no face")
    if not row.voiceprint:
        missing.append("no voiceprint")
    return missing


def missing_evidence(row: MatchOverview) -> list[str]:
    """Public reuse of the clearance rule (see _missing_evidence)."""

    return _missing_evidence(row)


def _normalised_vector(raw: Any, cluster: str) -> list[float]:
    if not isinstance(raw, list) or not raw:
        raise InvalidOperationError(
            f"voiceprint for cluster {cluster!r} has no vector; run "
            "embed_voices first"
        )
    try:
        vector = [float(value) for value in raw]
    except (TypeError, ValueError) as exc:
        raise InvalidOperationError(
            f"voiceprint for cluster {cluster!r} contains a non-numeric value; "
            "re-run embed_voices"
        ) from exc
    norm = math.sqrt(sum(value * value for value in vector))
    if not math.isfinite(norm) or norm == 0.0:
        raise InvalidOperationError(
            f"voiceprint for cluster {cluster!r} is a zero vector; re-run "
            "embed_voices"
        )
    return [value / norm for value in vector]



def _float_or_none(raw: Any) -> float | None:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    value = float(raw)
    return value if math.isfinite(value) else None


def _int_or_none(raw: Any) -> int | None:
    if isinstance(raw, bool) or not isinstance(raw, int):
        return None
    return int(raw)


def _samples_by_camera(
    tracks: Sequence[FaceClusterTrack],
) -> dict[str, list[float]]:
    """Detection timestamps of tracks grouped by camera source key."""
    by_camera: dict[str, list[float]] = defaultdict(list)
    for track in tracks:
        by_camera[track.source_key].extend(sorted(track.timestamps))
    return by_camera


def _detection_points(row: FaceTrack) -> list[tuple[float, float]]:
    """Per-detection box centres of a track, else its representative centre."""
    points: list[tuple[float, float]] = []
    for detection in row.detections or []:
        if not isinstance(detection, dict):
            continue
        cx = _float_or_none(detection.get("cx"))
        cy = _float_or_none(detection.get("cy"))
        if cx is not None and cy is not None:
            points.append((cx, cy))
    if points:
        return points
    return [(float(cast(Any, row.cx)), float(cast(Any, row.cy)))]

def _quality(raw: Any) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return 0.0
    return min(1.0, max(0.0, float(raw)))


async def _noop_progress(_value: float, _message: str) -> None:
    return None


__all__ = [
    "FACE_PRINT_DEDUPE_COSINE",
    "FaceClusterOverview",
    "FaceClusterSuggestion",
    "FaceClustersOverview",
    "MatchOverview",
    "MatchService",
    "SplitResult",
]
