"""Speaker-resolution write side: precedence chain, evidence rows, manual overrides.

Stage collaborator of ``TrackService`` (app.services.tracks): the facade
owns construction and delegates here. The logger keeps the
``dossier.tracks`` name so log patch points keep hitting.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, cast
from uuid import UUID

from app.core.exceptions import (
    InvalidOperationError,
    NotFoundError,
)
from app.core.ids import new_uuid7
from app.models.speaker_evidence import TurnSpeakerEvidence
from app.models.speaker_turn import SpeakerTurn
from app.repositories.person import PersonRepository, VoiceprintRepository
from app.repositories.track import (
    FaceIdentityMatchRepository,
    FaceTrackRepository,
    PersonMatchRepository,
    SpeakerTurnRepository,
    TurnSpeakerEvidenceRepository,
)
from app.repositories.unit_of_work import UnitOfWork
from app.services.paths import resolve_workspace_prefix
from app.services.speaker_evidence import (
    ASD_CORROBORATION_FLOOR,
    MANUAL_CONFIDENCE,
    UNATTRIBUTED_KIND,
    TurnDecision,
    asd_assessment,
    decide_turn,
    face_voice_assessment,
    face_voice_fractions,
    manual_assessment,
    mic_assessment,
    pool_window_vectors,
    voiceprint_assessment,
)
from app.services.thresholds import resolve_match_thresholds
from app.services.track_asd_math import (
    ASD_SCORER_CODE_VERSION as ASD_SCORER_CODE_VERSION,
)
from app.services.track_asd_math import (
    _aggregate_asd_scores as _aggregate_asd_scores,
)
from app.services.track_asd_math import (
    _compete_asd_scores as _compete_asd_scores,
)
from app.services.track_asd_math import (
    _smooth_asd_scores as _smooth_asd_scores,
)
from app.services.track_faces_math import (
    _NormalisedDetection as _NormalisedDetection,
)
from app.services.track_reads import TrackReads
from app.services.track_refs import (
    _is_number,
)
from app.services.track_voice_math import (
    _voice_windows as _voice_windows,
)
from app.services.track_voice_math import (
    _window_dbfs as _window_dbfs,
)
from app.services.voiceprints import load_voiceprint_entries_from_store
from app.storage.base import ObjectStore

logger = logging.getLogger("dossier.tracks")


@dataclass(frozen=True, slots=True)
class SpeakerResolutionOutcome:
    """Counts from one resolution run: materialised kinds across turns."""

    run_id: UUID
    total_turns: int
    by_kind: dict[str, int]
    unattributed: int


@dataclass(frozen=True, slots=True)
class TurnSpeakerOverrideOutcome:
    """One manual override as written by assign_turn_speaker."""

    turn_id: UUID
    person_id: UUID
    person_name: str
    kind: str
    score: float
    confidence: float
    resolved_at: datetime


def _window_covers_turn(
    window_start_s: float, window_end_s: float, turn_start_s: float, turn_end_s: float
) -> bool:
    """A stored voice window speaks for a turn when half of it lies inside."""

    duration = float(window_end_s) - float(window_start_s)
    if duration <= 0:
        return False
    overlap = min(float(window_end_s), float(turn_end_s)) - max(
        float(window_start_s), float(turn_start_s)
    )
    return overlap >= 0.5 * duration


def _attempt_summary(decision: TurnDecision, absent: dict[str, str]) -> list[dict[str, Any]]:
    """Every precedence kind's outcome, for the deciding row's detail."""

    summary: list[dict[str, Any]] = []
    for kind in ("mic", "voiceprint", "face_voice", "asd"):
        attempt = next((item for item in decision.attempts if item.kind == kind), None)
        if attempt is not None:
            summary.append(
                {
                    "kind": kind,
                    "outcome": attempt.detail.get("outcome"),
                    "person_id": str(attempt.person_id) if attempt.person_id is not None else None,
                    "person_name": attempt.person_name,
                    "score": attempt.score,
                }
            )
        else:
            summary.append(
                {
                    "kind": kind,
                    "outcome": absent.get(kind, "not_tried"),
                    "person_id": None,
                    "person_name": None,
                    "score": None,
                }
            )
    return summary


class TrackResolution:
    """Speaker-resolution write side: precedence chain, evidence rows, manual overrides."""

    def __init__(self, uow: UnitOfWork, *, reads: TrackReads, store: ObjectStore) -> None:
        self._uow = uow
        self._reads = reads
        self._store = store

    async def refresh_speaker_resolution(self, episode_id: UUID) -> None:
        """Best-effort re-resolution after an attribution-changing stage.

        Voice embeddings, ASD scores and face assignments all change what
        the resolution precedence chain would decide, and diarize runs
        *before* embed_voices/detect_asd in the analyze pipeline --
        without this tail the materialised attribution goes stale the
        moment a later stage lands. Same boundary as the speaker audit:
        a failure is logged and swallowed (prior materialised rows stay
        in place) because the stage that already committed must not fail
        for a downstream recompute. Re-resolution is idempotent and
        never touches manual evidence rows.
        """

        try:
            await self.resolve_speaker_turns(episode_id)
        except Exception:
            logger.exception("speaker resolution refresh failed for episode %s", episode_id)

    async def resolve_speaker_turns(self, episode_id: UUID) -> SpeakerResolutionOutcome:
        """Resolve every turn of an episode to a person, with evidence.

        Precedence per turn (app.services.speaker_evidence.decide_turn):
        manual override, confirmed mic match, margin-gated voiceprint,
        face-voice interval overlap, materialised ASD score, else
        unattributed. Auto evidence rows are regenerated wholesale;
        manual rows are operator-owned and survive untouched. The
        materialised columns on speaker_turn are rewritten in the same
        transaction as the evidence rows.
        """

        episode = await self._reads._episode(episode_id)
        sources = await self._reads._sources(episode.id)
        prefix = await resolve_workspace_prefix(self._store, episode, sources)
        turns = await self._uow.repo(SpeakerTurnRepository).list_for_episode(episode.id)
        run_id = new_uuid7()
        if not turns:
            return SpeakerResolutionOutcome(
                run_id=run_id, total_turns=0, by_kind={}, unattributed=0
            )
        floor, margin_bar, threshold_source = await resolve_match_thresholds(self._uow, None)
        people = await self._uow.repo(PersonRepository).search(show_id=episode.show_id, limit=500)
        names = {person.id: person.name for person in people}
        matches = await self._uow.repo(PersonMatchRepository).list_for_episode(episode.id)
        confirmed_mic: dict[str, UUID] = {
            match.cluster: match.person_id
            for match in matches
            if match.confirmed and match.person_id is not None and match.cluster.startswith("mic:")
        }
        face_matches = await self._uow.repo(FaceIdentityMatchRepository).list_for_episode(
            episode.id
        )
        track_person: dict[UUID, UUID] = {
            row.face_track_id: row.person_id
            for row in face_matches
            if row.confirmed and row.person_id is not None
        }
        face_tracks = await self._uow.repo(FaceTrackRepository).list_for_episode(episode.id)
        source_keys = {source.id: source.key for source in sources}
        assigned_tracks: list[tuple[UUID, str, float, float]] = [
            (
                track_person[track.id],
                source_keys.get(track.source_id, str(track.source_id)),
                float(cast(Any, track.start_s)),
                float(cast(Any, track.end_s)),
            )
            for track in face_tracks
            if track.id in track_person
        ]
        evidence_repo = self._uow.repo(TurnSpeakerEvidenceRepository)
        manual_rows = await evidence_repo.manual_for_turns([turn.id for turn in turns])
        # Voice windows / enrolled prints load lazily: episodes whose
        # turns all resolve at the mic step never touch the artifact.
        voice_state: dict[str, Any] = {"loaded": False, "error": None}
        windows_by_cluster: dict[str, list[tuple[float, float, list[float], float]]] = {}
        enrolled: dict[UUID, tuple[str, Sequence[float], str]] = {}

        async def load_voice_evidence() -> None:
            if voice_state["loaded"]:
                return
            voice_state["loaded"] = True
            try:
                entries = await load_voiceprint_entries_from_store(self._store, prefix)
            except InvalidOperationError as exc:
                voice_state["error"] = str(exc)
                logger.warning("voiceprint artifact unreadable for episode %s: %s", episode.id, exc)
                return
            if not entries:
                voice_state["error"] = "voiceprints artifact missing"
                return
            for entry in entries:
                cluster = entry.get("cluster")
                if not isinstance(cluster, str):
                    continue
                windows: list[tuple[float, float, list[float], float]] = []
                raw_windows = entry.get("windows")
                if isinstance(raw_windows, list):
                    for raw in raw_windows:
                        if not isinstance(raw, dict):
                            continue
                        vector = raw.get("vector")
                        start_s = raw.get("start_s")
                        end_s = raw.get("end_s")
                        if not isinstance(vector, list) or not _is_number(start_s):
                            continue
                        if not _is_number(end_s):
                            continue
                        quality = raw.get("quality")
                        windows.append(
                            (
                                float(cast(Any, start_s)),
                                float(cast(Any, end_s)),
                                [float(value) for value in vector if _is_number(value)],
                                float(cast(Any, quality)) if _is_number(quality) else 1.0,
                            )
                        )
                windows_by_cluster[cluster] = windows
            models = {
                str(entry["model"])
                for entry in entries
                if isinstance(entry.get("model"), str) and entry.get("model")
            }
            prints_by_person: dict[UUID, list[Sequence[float]]] = defaultdict(list)
            print_models: dict[UUID, str] = {}
            for model in sorted(models):
                for person_id, _name, embedding in await self._uow.repo(
                    VoiceprintRepository
                ).list_for_show(episode.show_id, model):
                    prints_by_person[person_id].append(embedding)
                    print_models[person_id] = model
            for person_id, embeddings in prints_by_person.items():
                pooled = pool_window_vectors([(vector, 1.0) for vector in embeddings])
                if pooled is not None and person_id in names:
                    enrolled[person_id] = (names[person_id], pooled, print_models[person_id])

        decisions: list[tuple[SpeakerTurn, TurnDecision, dict[str, str], dict[str, str]]] = []
        by_kind: dict[str, int] = defaultdict(int)
        for turn in turns:
            start_s = float(cast(Any, turn.start_s))
            end_s = float(cast(Any, turn.end_s))
            manual_row = manual_rows.get(turn.id)
            if manual_row is not None and manual_row.person_id is not None:
                manual_person = manual_row.person_id
                decision = decide_turn(
                    manual=manual_assessment(manual_person, names.get(manual_person))
                )
                decisions.append((turn, decision, {}, {}))
                by_kind[decision.kind] += 1
                continue
            mic_person_id = confirmed_mic.get(turn.cluster)
            mic = (
                mic_assessment(mic_person_id, names.get(mic_person_id))
                if mic_person_id is not None
                else None
            )
            absent: dict[str, str] = {}
            if mic is None:
                absent["mic"] = (
                    "cluster_not_mic"
                    if not turn.cluster.startswith("mic:")
                    else "mic_unconfirmed_or_unassigned"
                )
                await load_voice_evidence()
                if voice_state["error"] is not None and not windows_by_cluster:
                    absent["voiceprint"] = "artifact_unavailable"
                window_vectors = [
                    (vector, quality)
                    for w_start, w_end, vector, quality in windows_by_cluster.get(turn.cluster, [])
                    if _window_covers_turn(w_start, w_end, start_s, end_s)
                ]
                voiceprint = voiceprint_assessment(
                    window_vectors,
                    enrolled,
                    floor=floor,
                    margin_bar=margin_bar,
                    threshold_source=threshold_source,
                )
                if voiceprint is None:
                    absent["voiceprint"] = (
                        "no_enrolled_voiceprints" if not enrolled else "no_stored_windows_in_turn"
                    )
            else:
                voiceprint = None
            face_voice = None
            if mic is None and (voiceprint is None or not voiceprint.accepted):
                fractions = face_voice_fractions(start_s, end_s, assigned_tracks)
                face_voice = face_voice_assessment(fractions, names)
                if face_voice is None:
                    absent["face_voice"] = "no_assigned_face_track_overlap"
            asd = None
            if (
                mic is None
                and (voiceprint is None or not voiceprint.accepted)
                and (face_voice is None or not face_voice.accepted)
            ):
                asd_score = float(cast(Any, turn.asd_score)) if turn.asd_score is not None else None
                asd_person_id = (
                    track_person.get(turn.face_track_id) if turn.face_track_id is not None else None
                )
                asd = asd_assessment(
                    asd_score,
                    asd_person_id,
                    names.get(asd_person_id) if asd_person_id is not None else None,
                )
                if asd is None:
                    absent["asd"] = "no_materialised_asd_score"
            decision = decide_turn(mic=mic, voiceprint=voiceprint, face_voice=face_voice, asd=asd)
            fingerprints = {
                "mic": f"mic-confirm:{turn.cluster}",
                "voiceprint": (
                    f"voiceprint:{voiceprint.detail.get('model', 'none')}"
                    f":floor={floor}:margin={margin_bar}:src={threshold_source}"
                    if voiceprint is not None
                    else "voiceprint:unavailable"
                ),
                "face_voice": "face-voice:interval-overlap:v1:min_fraction=0.5",
                "asd": f"asd:floor={ASD_CORROBORATION_FLOOR}:materialised-top-track",
                UNATTRIBUTED_KIND: "unattributed:v1",
            }
            decisions.append((turn, decision, absent, fingerprints))
            by_kind[decision.kind] += 1
        async with self._uow.transaction():
            await evidence_repo.delete_auto_for_episode(episode.id)
            for turn, decision, absent, fps_map in decisions:
                if decision.kind == "manual":
                    turn.resolved_person_id = decision.person_id
                    turn.resolution_confidence = decision.confidence
                    turn.resolution_kind = "manual"
                    continue
                absent_clean = absent
                summary = _attempt_summary(decision, absent_clean)
                for attempt in decision.attempts:
                    is_winner = (
                        decision.kind != UNATTRIBUTED_KIND
                        and attempt.kind == decision.kind
                        and attempt.person_id == decision.person_id
                    )
                    if attempt.person_id is None:
                        continue
                    detail: dict[str, Any] = dict(attempt.detail)
                    if is_winner:
                        detail["attempts"] = summary
                    await evidence_repo.add(
                        TurnSpeakerEvidence(
                            turn_id=turn.id,
                            episode_id=episode.id,
                            person_id=attempt.person_id,
                            kind=attempt.kind,
                            score=attempt.score,
                            detail=detail,
                            fingerprint=fps_map.get(attempt.kind, decision.kind),
                            run_id=run_id,
                        )
                    )
                if decision.kind == UNATTRIBUTED_KIND:
                    best_kind = next(
                        (
                            attempt.kind
                            for attempt in decision.attempts
                            if attempt.person_id is not None
                        ),
                        None,
                    )
                    await evidence_repo.add(
                        TurnSpeakerEvidence(
                            turn_id=turn.id,
                            episode_id=episode.id,
                            person_id=None,
                            kind=UNATTRIBUTED_KIND,
                            score=None,
                            detail={
                                "outcome": "unattributed",
                                "best_attempt_kind": best_kind,
                                "attempts": summary,
                            },
                            fingerprint=fps_map.get(UNATTRIBUTED_KIND, "unattributed:v1"),
                            run_id=run_id,
                        )
                    )
                turn.resolved_person_id = decision.person_id
                turn.resolution_confidence = decision.confidence
                turn.resolution_kind = decision.kind
        return SpeakerResolutionOutcome(
            run_id=run_id,
            total_turns=len(turns),
            by_kind=dict(by_kind),
            unattributed=int(by_kind.get(UNATTRIBUTED_KIND, 0)),
        )

    async def assign_turn_speaker(
        self, episode_id: UUID, turn_id: UUID, person_id: UUID
    ) -> TurnSpeakerOverrideOutcome:
        """Write the operator's manual override for one turn, immediately."""

        episode = await self._reads._episode(episode_id)
        turn = await self._uow.repo(SpeakerTurnRepository).get(turn_id)
        if turn is None or turn.episode_id != episode.id:
            raise NotFoundError("SpeakerTurn", turn_id)
        person = await self._uow.repo(PersonRepository).require(person_id)
        if person.show_id != episode.show_id:
            raise InvalidOperationError("the person does not belong to this episode's show")
        evidence_repo = self._uow.repo(TurnSpeakerEvidenceRepository)
        async with self._uow.transaction():
            await evidence_repo.delete_manual_for_turn(turn.id)
            row = await evidence_repo.add(
                TurnSpeakerEvidence(
                    turn_id=turn.id,
                    episode_id=episode.id,
                    person_id=person.id,
                    kind="manual",
                    score=MANUAL_CONFIDENCE,
                    detail={
                        "outcome": "accepted",
                        "basis": "operator override",
                        "previous_kind": turn.resolution_kind,
                        "previous_person_id": (
                            str(turn.resolved_person_id)
                            if turn.resolved_person_id is not None
                            else None
                        ),
                    },
                    fingerprint="manual:operator-override",
                    run_id=None,
                )
            )
            turn.resolved_person_id = person.id
            turn.resolution_confidence = MANUAL_CONFIDENCE
            turn.resolution_kind = "manual"
        return TurnSpeakerOverrideOutcome(
            turn_id=turn.id,
            person_id=person.id,
            person_name=person.name,
            kind="manual",
            score=MANUAL_CONFIDENCE,
            confidence=MANUAL_CONFIDENCE,
            resolved_at=row.resolved_at or datetime.now(UTC),
        )
