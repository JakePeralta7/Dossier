"""Mic/voice cluster writes for MatchService: carry-over and confirm.

Stage collaborator of the MatchService facade (app.services.matches).
"""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from collections.abc import Sequence
from uuid import UUID

from app.config import settings
from app.core.enums import SourceKind
from app.core.exceptions import (
    ConflictError,
    InvalidOperationError,
    NotFoundError,
)
from app.models.face_track import FaceTrack
from app.models.person import Person
from app.models.person_match import PersonMatch
from app.models.source import Source
from app.models.speaker_turn import SpeakerTurn
from app.repositories.episode import SourceRepository
from app.repositories.person import (
    MicRepository,
    PersonRepository,
)
from app.repositories.track import (
    PersonMatchRepository,
    SpeakerTurnRepository,
)
from app.repositories.unit_of_work import UnitOfWork
from app.services.match_dtos import (
    CarryoverConfirmResult,
    CarryoverPreview,
    CarryoverPreviewRow,
    CarryoverSelection,
    CarryoverTier,
    SplitResult,
)
from app.services.match_reads import MatchReads
from app.services.match_reads import (
    missing_evidence as missing_evidence,
)
from app.services.match_write import MatchWrite, _match_snapshot

logger = logging.getLogger("dossier.matches")


class MatchMic:
    """Stage collaborator of MatchService."""

    def __init__(self, uow: UnitOfWork, *, reads: MatchReads, write: MatchWrite) -> None:
        self._uow = uow
        self._reads = reads
        self._write = write

    async def preview_carryover(self, episode_id: UUID) -> CarryoverPreview:
        """Propose mic carry-over from the latest prior episode; never writes.

        Rows exist only for this episode's unconfirmed ``mic:<key>`` clusters
        (diarizer ``S<n>`` clusters abstain entirely). The template is the
        latest prior episode of the same show by creation order, joined by
        exact mic key from its confirmed mic matches. Voiceprint scores are
        not consulted anywhere in this preview.
        """

        episode = await self._reads.require_episode(episode_id)
        template = await self._write._carryover_template(episode)
        if template is None:
            return CarryoverPreview(
                episode_id=episode_id,
                template_episode_id=None,
                template_episode_title=None,
                rows=(),
            )
        template_title = template.title.strip() or None
        overview_rows = await self._reads.overview(episode_id)
        mic_rows = [
            row for row in overview_rows if row.cluster.startswith("mic:") and not row.confirmed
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
        template_matches = await self._uow.repo(PersonMatchRepository).list_for_episode(template.id)
        template_people = {
            person.id: person
            for person in await self._uow.repo(PersonRepository).list_by_ids(
                {match.person_id for match in template_matches if match.person_id is not None}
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
            return {source.key: source for source in rows if source.kind == SourceKind.MIC}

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
                raise InvalidOperationError(f"cluster {name!r} is selected more than once")
            names.append(name)
            if selection.person_id in seen_persons:
                raise InvalidOperationError(
                    "each person may be selected only once in a carry-over batch"
                )
            seen_persons.add(selection.person_id)

        matches_repo = self._uow.repo(PersonMatchRepository)
        confirmed_matches: list[PersonMatch] = []
        async with (
            self._write.conflict_on_retryable(
                "the mic mappings were updated concurrently; retry the operation"
            ),
            self._uow.transaction(),
        ):
            episode = await self._write._lock_episode(episode_id)
            template = await self._write._carryover_template(episode)
            if template is None:
                raise InvalidOperationError(
                    "this show has no earlier episode to carry mic mappings over from"
                )
            # Validate the whole batch before writing a single row.
            existing_by_cluster: dict[str, PersonMatch | None] = {}
            person_by_cluster: dict[str, Person] = {}
            for name, selection in zip(names, selections, strict=True):
                if not name.startswith("mic:"):
                    raise InvalidOperationError(
                        f"carry-over applies only to dedicated mic clusters, not {name!r}"
                    )
                await self._write._require_known_cluster(episode_id, name)
                existing = await matches_repo.for_cluster(episode_id, name)
                if existing is not None and existing.confirmed:
                    raise InvalidOperationError(f"cluster {name!r} is already confirmed")
                existing_by_cluster[name] = existing
                person = await self._uow.repository(Person).require(selection.person_id)
                if person.show_id != episode.show_id:
                    raise InvalidOperationError("the person belongs to a different show")
                person_by_cluster[name] = person
            sources_by_key = {
                source.key: source
                for source in await self._uow.repo(SourceRepository).list_for_episode(episode_id)
                if source.kind == SourceKind.MIC
            }
            method = f"carryover:{template.id}"
            for name in names:
                person = person_by_cluster[name]
                existing = existing_by_cluster[name]
                before = _match_snapshot(existing)
                match = existing
                if match is None:
                    match = await matches_repo.add(PersonMatch(episode_id=episode_id, cluster=name))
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
                await self._write._record_event(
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
                            "stream_index": (source.stream_index if source is not None else None),
                            "container": (
                                _container_basename(source.path) if source is not None else None
                            ),
                        },
                    },
                )
                confirmed_matches.append(match)
        await self._write._refresh_attribution(episode_id)
        return CarryoverConfirmResult(
            template_episode_id=template.id,
            matches=tuple(confirmed_matches),
        )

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
        async with (
            self._write.conflict_on_retryable(
                f"cluster {name!r} was updated concurrently; retry the operation"
            ),
            self._uow.transaction(),
        ):
            # Lock first, then read: a concurrent stamp or merge for this
            # episode cannot change the row between our read and write.
            episode = await self._write._lock_episode(episode_id)
            await self._write._require_known_cluster(episode_id, name)
            existing = await matches.for_cluster(episode_id, name)

            person = None
            if person_id is not None:
                person = await self._uow.repository(Person).require(person_id)
                if person.show_id != episode.show_id:
                    raise InvalidOperationError("the person belongs to a different show")

            track = None
            if face_track_id is not None:
                track = await self._uow.repository(FaceTrack).require(face_track_id)
                if track.episode_id != episode_id:
                    raise InvalidOperationError("the face track belongs to a different episode")

            if confirmed and person is None:
                raise InvalidOperationError("a match must name a person before it can be confirmed")

            before = _match_snapshot(existing)
            match = existing
            if match is None:
                match = await matches.add(PersonMatch(episode_id=episode_id, cluster=name))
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
                await self._write._sync_faceprint(
                    person_id=match.person_id,
                    episode_id=episode_id,
                    track=track,
                )
            await self._write._record_event(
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
        await self._write._refresh_attribution(episode_id)
        return match

    async def merge_clusters(self, episode_id: UUID, from_cluster: str, into_cluster: str) -> int:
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
        async with (
            self._write.conflict_on_retryable(
                f"merge of {source!r} into {target!r} was updated concurrently; retry the operation"
            ),
            self._uow.transaction(),
        ):
            await self._write._lock_episode(episode_id)
            turns = await turns_repo.list_for_episode(episode_id)
            matches = await matches_repo.list_for_episode(episode_id)
            known = {turn.cluster for turn in turns} | {match.cluster for match in matches}
            # A duplicate merge that lost the race finds the source gone
            # after waiting for the lock; that is a retryable conflict.
            if source not in known:
                raise ConflictError(
                    f"cluster {source!r} no longer exists in this episode; retry the operation"
                )
            if target not in known:
                raise InvalidOperationError(
                    f"cluster {target!r} has no speaker turns in this episode"
                )

            source_match = next((match for match in matches if match.cluster == source), None)
            target_match = next((match for match in matches if match.cluster == target), None)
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
            moved_turn_ids = [turn.id for turn in turns if turn.cluster == source]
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
                        target_match.face_track_id = source_match.face_track_id
                        target_match.confirmed = source_match.confirmed
                        target_match.method = source_match.method
                        target_match.score = source_match.score
                        target_match.margin = source_match.margin
                    await self._uow.session.delete(source_match)
            await self._uow.session.flush()
            await self._write._record_event(
                episode_id=episode_id,
                cluster=target,
                action="merge",
                person_id=(target_match.person_id if target_match is not None else None),
                face_track_id=(target_match.face_track_id if target_match is not None else None),
                from_cluster=source,
                payload={
                    "moved_turn_ids": [str(turn_id) for turn_id in moved_turn_ids],
                    "moved": len(moved_turn_ids),
                    "before": before,
                    "after": _match_snapshot(target_match),
                },
            )
            moved = len(moved_turn_ids)
        logger.info(
            "merged cluster %s into %s for episode %s (%d turns)",
            source,
            target,
            episode_id,
            moved,
        )
        await self._write._refresh_attribution(episode_id)
        return moved

    async def unconfirm(self, episode_id: UUID, cluster: str) -> PersonMatch:
        """Keep the assignment as a suggestion but stop exporting it."""

        name = cluster.strip()
        if not name:
            raise InvalidOperationError("cluster must not be empty")
        matches = self._uow.repo(PersonMatchRepository)
        async with (
            self._write.conflict_on_retryable(
                f"cluster {name!r} was updated concurrently; retry the operation"
            ),
            self._uow.transaction(),
        ):
            await self._write._lock_episode(episode_id)
            existing = await matches.for_cluster(episode_id, name)
            if existing is None:
                raise NotFoundError("match", f"{episode_id}/{name}")
            before = _match_snapshot(existing)
            existing.confirmed = False
            await self._uow.session.flush()
            await self._uow.session.refresh(existing)
            await self._write._record_event(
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
        await self._write._refresh_attribution(episode_id)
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
        async with (
            self._write.conflict_on_retryable(
                f"split of {source!r} was updated concurrently; retry the operation"
            ),
            self._uow.transaction(),
        ):
            await self._write._lock_episode(episode_id)
            turns = await turns_repo.list_for_episode(episode_id)
            matches = await matches_repo.list_for_episode(episode_id)
            known = {turn.cluster for turn in turns} | {match.cluster for match in matches}
            # A merge that won the race removed the source while this split
            # waited for the lock: retry against the new layout.
            if source not in known:
                raise ConflictError(
                    f"cluster {source!r} no longer exists in this episode; retry the operation"
                )

            by_id = {turn.id: turn for turn in turns}
            selected: list[SpeakerTurn] = []
            for turn_id in ordered:
                turn = by_id.get(turn_id)
                if turn is None or turn.cluster != source:
                    raise InvalidOperationError(
                        f"turn {turn_id} does not belong to cluster {source!r}"
                    )
                selected.append(turn)

            target = requested
            if target is None:
                index = 1
                while f"{source}:s{index}" in known:
                    index += 1
                target = f"{source}:s{index}"
            elif target == source:
                raise InvalidOperationError("choose a different cluster name")
            elif target in known:
                # Never reuse a cluster that already has turns or a match:
                # resetting its match would discard a human identification.
                raise InvalidOperationError(f"cluster {target!r} already exists in this episode")

            source_match = next((match for match in matches if match.cluster == source), None)
            before = {
                "source": _match_snapshot(source_match),
                "target": None,
            }
            selected_ids = {turn.id for turn in selected}
            emptied = not any(
                turn.cluster == source and turn.id not in selected_ids for turn in turns
            )
            if emptied and source_match is not None and source_match.confirmed:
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
            await self._write._record_event(
                episode_id=episode_id,
                cluster=target,
                action="split",
                from_cluster=source,
                payload={
                    "moved_turn_ids": [str(turn.id) for turn in selected],
                    "moved": len(selected),
                    "source_match": source_outcome,
                    "before": before,
                    "after": _match_snapshot(target_match),
                },
            )
            result = SplitResult(cluster=target, moved=len(selected))
        await self._write._refresh_attribution(episode_id)
        return result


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
            f"Mic title names {title.name}; the template episode has no match for this mic.",
        )
    return (
        "none",
        None,
        "No template or title proposal for this mic.",
    )
