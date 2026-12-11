"""Advisory identity suggestions: who might be speaking, who might be on screen.

Read-only by construction: the service never creates or changes a
``person_match`` row, never sets ``confirmed`` and therefore never satisfies
export clearance. A suggestion is a threshold verdict (``accepted``), not a
human decision; accepting one in the UI still goes through
:class:`app.services.matches.MatchService`.

Scores are cosine *similarities* between one diarization cluster (or face
track) and a per-person centroid, built exactly like the voice calibrator
builds its centroids: unit-normalise every stored sample, average,
re-normalise. Voice candidates are gated by the shared voice resolver, so
they use the same gates as the Pensieve handoff; face candidates are gated
by the parallel face resolver. ``match_floor``/``match_margin``
(and their face counterparts) are similarities: a cosine distance is never
compared to them. Two opt-in voice calibrations default off and leave that
behaviour byte-identical: AS-norm against an impostor cohort of other
people's enrolled samples (``voice_asnorm``) and a monotone
quality penalty on the voice gate (``voice_qmf_k``); when both are off the
scores below are exactly the raw cosines and the resolved floors.

Only ids, names, scores, margins and booleans leave this module; biometric
vectors never appear in a result or a log line.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast
from uuid import UUID

import numpy as np

from app.checks import expected_embedding_dimension
from app.config import settings
from app.core.exceptions import InvalidOperationError
from app.embed.face import FACE_EMBED_OUTPUT_DIMENSIONS
from app.models.episode import Episode
from app.models.face_track import FaceTrack
from app.models.speaker_turn import SpeakerTurn
from app.repositories.episode import SourceRepository
from app.repositories.person import FaceprintRepository, VoiceprintRepository
from app.repositories.track import FaceTrackRepository, SpeakerTurnRepository
from app.repositories.unit_of_work import UnitOfWork
from app.services.base import BaseService
from app.services.paths import resolve_workspace_prefix
from app.services.thresholds import resolve_face_thresholds, resolve_match_thresholds
from app.services.voiceprints import load_voiceprint_entries_from_store
from app.storage import datasets_store
from app.storage.base import ObjectStore

Evidence = Literal["voice", "face"]

# Skip reasons are stable strings: the API returns them and the UI shows them.
SKIP_NO_TURNS = "no current turns"
SKIP_NO_VOICEPRINTS = "missing voiceprints.json"
SKIP_NO_ENTRIES = "no voiceprint entries"
SKIP_NO_SHOW_VOICEPRINTS = "no show voiceprints"
SKIP_FACE_NOT_CONFIGURED = "face identity not configured"
SKIP_NO_FACEPRINTS = "no faceprints"
SKIP_TRACK_WITHOUT_EMBEDDING = "track without embedding"
SKIP_TRACK_MODEL_MISMATCH = "track embedding model mismatch"

# Legacy tracks (embedded before provenance was recorded) carry no
# ``embedding_model``. They were produced by the historical default
# backend, SFace, so they are accepted only while SFace remains the
# configured backend; any other configured backend must re-embed.
LEGACY_FACE_EMBED_MODEL = "sface"

# Minimum AS-norm cohort size (usable impostor sample vectors for one
# candidate). Below it the adjustment is a no-op and the raw cosine stands:
# a handful of impostors cannot estimate a mean/std worth trusting.
AS_NORM_MIN_COHORT = 8


@dataclass(frozen=True, slots=True)
class IdentityCandidate:
    """One ranked person for a cluster or track.

    ``margin`` is the top-1/top-2 gap (``1.0`` when only one person is
    enrolled) and ``accepted`` is the top-1 verdict: both gates were met.
    """

    person_id: UUID
    person_name: str
    score: float
    margin: float
    accepted: bool
    evidence: Evidence


@dataclass(frozen=True, slots=True)
class FaceSuggestion:
    """One face track on screen during a cluster, with its ranked people."""

    face_track_id: UUID
    cluster: str
    start_s: float
    end_s: float
    quality: float
    candidates: list[IdentityCandidate]


@dataclass(frozen=True, slots=True)
class ClusterSuggestion:
    """The voice and face suggestions for one diarization cluster."""

    cluster: str
    voice_quality: float
    voice_candidates: list[IdentityCandidate]
    face_suggestions: list[FaceSuggestion]


@dataclass(frozen=True, slots=True)
class IdentitySuggestions:
    """The whole advisory result for one episode."""

    episode_id: UUID
    match_floor: float
    match_margin: float
    threshold_source: str
    face_match_floor: float
    face_match_margin: float
    face_threshold_source: str
    clusters: list[ClusterSuggestion]
    skipped: list[str]


class IdentityService(BaseService):
    """Suggest known show members for each voice cluster and face track."""

    def __init__(
        self,
        uow: UnitOfWork,
        *,
        store: ObjectStore | None = None,
    ) -> None:
        super().__init__(uow)
        self._store = datasets_store(settings, injected=store)

    async def suggest(self, episode_id: UUID) -> IdentitySuggestions:
        """Rank show people for the episode's clusters and face tracks.

        An unknown episode is a 404; a missing artifact or an empty roster is
        not an error, it is a reason in ``skipped``.
        """

        episode: Episode = await self._uow.repository(Episode).require(episode_id)
        turns = await self._uow.repo(SpeakerTurnRepository).list_for_episode(
            episode_id
        )
        floor, margin, threshold_source = await resolve_match_thresholds(
            self._uow, None
        )
        face_floor, face_margin, face_threshold_source = (
            await resolve_face_thresholds(self._uow, None)
        )
        skipped: list[str] = []

        clusters_present = {turn.cluster for turn in turns}
        if not clusters_present:
            skipped.append(SKIP_NO_TURNS)

        sources = await self._uow.repo(SourceRepository).list_for_episode(
            episode_id
        )
        # No resolvable workspace reads the same as a missing artifact: a
        # skip reason, never an error.
        try:
            prefix = await resolve_workspace_prefix(self._store, episode, sources)
        except InvalidOperationError:
            entries = None
        else:
            entries = await load_voiceprint_entries_from_store(self._store, prefix)
        if entries is None:
            skipped.append(SKIP_NO_VOICEPRINTS)
            entries = []
        elif not entries:
            skipped.append(SKIP_NO_ENTRIES)

        voice_model = settings.voice_backend
        voice_rows = await self._uow.repo(VoiceprintRepository).list_for_show(
            episode.show_id, voice_model
        )
        voice_centroids = _centroids(voice_rows)
        # AS-norm cohorts stay in-process (biometric vectors never leave
        # this module) and exist only when the opt-in is on; the default
        # path builds nothing and scores raw cosines exactly as before.
        asnorm_cohorts: dict[UUID, Sequence[np.ndarray]] | None = None
        if settings.voice_asnorm:
            samples = _samples_by_person(voice_rows)
            asnorm_cohorts = {
                person_id: _cohort_excluding(samples, person_id)
                for person_id in voice_centroids
            }
        if not voice_centroids:
            skipped.append(SKIP_NO_SHOW_VOICEPRINTS)

        face_prints: list[tuple[UUID, str, list[float]]] = []
        tracks: list[FaceTrack] = []
        face_model = settings.face_embed_backend
        if face_model is None:
            skipped.append(SKIP_FACE_NOT_CONFIGURED)
        else:
            face_prints = await self._uow.repo(FaceprintRepository).list_for_show(
                episode.show_id, face_model
            )
            if not face_prints:
                skipped.append(SKIP_NO_FACEPRINTS)
            tracks = await self._uow.repo(FaceTrackRepository).list_for_episode(
                episode_id
            )
        face_centroids = _centroids(face_prints)

        by_cluster: dict[str, dict[str, Any]] = {}
        for entry in entries:
            cluster = entry.get("cluster")
            if isinstance(cluster, str) and cluster and cluster not in by_cluster:
                by_cluster[cluster] = entry

        suggestions: list[ClusterSuggestion] = []
        for cluster in sorted(by_cluster):
            entry = by_cluster[cluster]
            if cluster not in clusters_present:
                # A merge or split changed the turns after embed_voices ran.
                skipped.append(f"stale cluster {cluster!r}: no speaker turns")
                continue
            entry_model = entry.get("model")
            if entry_model != voice_model:
                skipped.append(
                    f"cluster {cluster!r}: voiceprint model {entry_model!r} "
                    f"is not the configured {voice_model!r}"
                )
                continue
            dimension = entry.get("dim")
            expected = expected_embedding_dimension("voice")
            if not isinstance(dimension, int) or dimension != expected:
                skipped.append(
                    f"cluster {cluster!r}: voiceprint dimension {dimension!r} "
                    f"is not {expected}"
                )
                continue
            query = _unit(entry.get("vector"), expected)
            if query is None:
                skipped.append(
                    f"cluster {cluster!r}: voiceprint has no usable vector"
                )
                continue
            query_quality = _quality(entry.get("quality"))
            # QMF-lite: a low-quality query must clear a higher gate. The
            # reported top-level ``match_floor`` stays the resolved floor;
            # this effective floor only gates this cluster's voice verdict.
            # With the default ``voice_qmf_k = 0`` it is the floor itself.
            effective_floor = _effective_floor(
                floor, query_quality, float(settings.voice_qmf_k)
            )
            suggestions.append(
                ClusterSuggestion(
                    cluster=cluster,
                    voice_quality=query_quality,
                    voice_candidates=_rank(
                        query,
                        voice_centroids,
                        effective_floor,
                        margin,
                        "voice",
                        asnorm_cohorts=asnorm_cohorts,
                    ),
                    face_suggestions=_face_suggestions(
                        turns=[
                            turn for turn in turns if turn.cluster == cluster
                        ],
                        tracks=tracks,
                        centroids=face_centroids,
                        face_floor=face_floor,
                        face_margin=face_margin,
                        skipped=skipped,
                        face_model=face_model,
                    ),
                )
            )

        return IdentitySuggestions(
            episode_id=episode.id,
            match_floor=floor,
            match_margin=margin,
            threshold_source=threshold_source,
            face_match_floor=face_floor,
            face_match_margin=face_margin,
            face_threshold_source=face_threshold_source,
            clusters=suggestions,
            skipped=list(dict.fromkeys(skipped)),
        )


def _face_suggestions(
    *,
    turns: Sequence[SpeakerTurn],
    tracks: Sequence[FaceTrack],
    centroids: dict[UUID, tuple[str, np.ndarray]],
    face_floor: float,
    face_margin: float,
    skipped: list[str],
    face_model: str | None,
) -> list[FaceSuggestion]:
    """Face candidates for the tracks that overlap one cluster's turns.

    A track can be on screen across several clusters; each cluster gets its
    own advisory entry. Without enrolled faceprints there is nothing to rank,
    so no suggestion is produced at all.

    Provenance gate: a track whose stored ``embedding_model`` is set and
    differs from the configured ``face_model`` was embedded by another
    backend, so its vector is not comparable to the enrolled faceprints
    and the track is skipped. A ``None`` model is a legacy row from before
    provenance was recorded; those embeddings came from the historical
    default (SFace), so they are accepted only while ``sface`` is the
    configured backend and skipped (same reason) otherwise. A set
    ``embedding_dim`` must also match the configured backend's raw width
    (128 SFace / 512 ArcFace), otherwise the track is skipped the same way.
    """

    if not centroids:
        return []
    suggestions: list[FaceSuggestion] = []
    seen: set[UUID] = set()
    for track in tracks:
        if track.id in seen:
            continue
        if not any(_overlaps(track, turn) for turn in turns):
            continue
        seen.add(track.id)
        if not face_provenance_accepted(
            track.embedding_model,
            face_model,
            getattr(track, "embedding_dim", None),
        ):
            skipped.append(SKIP_TRACK_MODEL_MISMATCH)
            continue
        query = (
            None
            if track.embedding is None
            else _unit(track.embedding, expected_embedding_dimension("face"))
        )
        if query is None:
            skipped.append(SKIP_TRACK_WITHOUT_EMBEDDING)
            continue
        suggestions.append(
            FaceSuggestion(
                face_track_id=track.id,
                cluster=track.cluster,
                start_s=float(track.start_s),
                end_s=float(track.end_s),
                quality=float(track.quality),
                candidates=_rank(query, centroids, face_floor, face_margin, "face"),
            )
        )
    suggestions.sort(
        key=lambda suggestion: (suggestion.start_s, str(suggestion.face_track_id))
    )
    return suggestions


def face_provenance_accepted(
    track_model: str | None,
    configured_model: str | None,
    track_dim: int | None = None,
) -> bool:
    """Whether a track embedding may be compared to ``configured_model`` prints.

    A set model must match the configured backend exactly. ``None`` marks
    a legacy row embedded before provenance existed: those vectors came
    from the historical default backend, so they are accepted only when
    that backend is still the configured one.

    When ``track_dim`` is set it must also equal the configured backend's
    raw output width (128 for SFace, 512 for ArcFace; see
    :data:`app.embed.face.FACE_EMBED_OUTPUT_DIMENSIONS`), so a same-name
    artifact swap cannot mix embedding semantics under one model label.
    Backends without a known raw width impose no dimension check.
    """

    if track_model is not None:
        if track_model != configured_model:
            return False
    elif configured_model != LEGACY_FACE_EMBED_MODEL:
        return False
    if track_dim is not None and configured_model is not None:
        expected_dim = FACE_EMBED_OUTPUT_DIMENSIONS.get(configured_model)
        if expected_dim is not None and track_dim != expected_dim:
            return False
    return True


def _face_provenance_accepted(
    track_model: str | None,
    configured_model: str | None,
    track_dim: int | None = None,
) -> bool:
    """Backward-compatible alias for :func:`face_provenance_accepted`."""

    return face_provenance_accepted(track_model, configured_model, track_dim)


def _overlaps(track: FaceTrack, turn: SpeakerTurn) -> bool:
    return track.start_s <= float(cast(Any, turn.end_s)) and float(
        cast(Any, turn.start_s)
    ) <= track.end_s


def _centroids(
    rows: Sequence[tuple[UUID, str, list[float]]],
) -> dict[UUID, tuple[str, np.ndarray]]:
    """Per-person mean of unit vectors, re-normalised.

    This is the calibrator's centroid definition, so a suggestion score means
    the same thing as a calibrated trial score. Rows whose embedding is
    unusable (wrong shape, non-finite or zero) are ignored.
    """

    samples: dict[UUID, list[np.ndarray]] = {}
    names: dict[UUID, str] = {}
    for person_id, person_name, embedding in rows:
        vector = _unit(embedding)
        if vector is None:
            continue
        samples.setdefault(person_id, []).append(vector)
        names[person_id] = person_name
    centroids: dict[UUID, tuple[str, np.ndarray]] = {}
    for person_id, vectors in samples.items():
        centroid = _unit(np.mean(vectors, axis=0))
        if centroid is not None:
            centroids[person_id] = (names[person_id], centroid)
    return centroids


def _samples_by_person(
    rows: Sequence[tuple[UUID, str, list[float]]],
) -> dict[UUID, list[np.ndarray]]:
    """Usable stored sample vectors per person, unit-normalised.

    Same row filter as :func:`_centroids` (wrong shape, non-finite or zero
    vectors ignored), but the per-sample vectors are kept instead of being
    averaged: they are the AS-norm cohort source.
    """

    samples: dict[UUID, list[np.ndarray]] = {}
    for person_id, _person_name, embedding in rows:
        vector = _unit(embedding)
        if vector is None:
            continue
        samples.setdefault(person_id, []).append(vector)
    return samples


def _cohort_excluding(
    samples_by_person: dict[UUID, list[np.ndarray]], excluded_person_id: UUID
) -> list[np.ndarray]:
    """Every other person's sample vectors, never the candidate's own."""

    cohort: list[np.ndarray] = []
    for person_id, vectors in samples_by_person.items():
        if person_id != excluded_person_id:
            cohort.extend(vectors)
    return cohort


def _as_norm_score(
    score: float,
    query: np.ndarray,
    enrollment: np.ndarray,
    cohort: Sequence[np.ndarray],
) -> float:
    """AS-norm (adaptive s-norm) of one cosine score against a cohort.

    ``score`` is ``cos(query, enrollment)``; the cohort holds impostor unit
    vectors. With population mean/std ``(mu_q, sigma_q)`` of the
    query-vs-cohort cosines and ``(mu_e, sigma_e)`` of the
    enrollment-vs-cohort cosines, the standard s-norm combination is
    ``0.5 * ((score - mu_q) / sigma_q + (score - mu_e) / sigma_e)``.

    Guards return the raw ``score`` unchanged: a cohort below
    :data:`AS_NORM_MIN_COHORT` vectors, or a cohort with zero variance on
    either side (no spread to normalise by). Inputs must be unit vectors
    of one dimension, as produced by :func:`_unit`; the result is z-like
    and unbounded, not a cosine.
    """

    if len(cohort) < AS_NORM_MIN_COHORT:
        return score
    matrix = np.vstack(cohort)
    query_scores = matrix @ query
    enrollment_scores = matrix @ enrollment
    mu_q = float(np.mean(query_scores))
    sigma_q = float(np.std(query_scores))
    mu_e = float(np.mean(enrollment_scores))
    sigma_e = float(np.std(enrollment_scores))
    if (
        sigma_q <= 0.0
        or sigma_e <= 0.0
        or not np.isfinite([mu_q, sigma_q, mu_e, sigma_e]).all()
    ):
        return score
    return 0.5 * ((score - mu_q) / sigma_q + (score - mu_e) / sigma_e)


def _effective_floor(floor: float, query_quality: float, qmf_k: float) -> float:
    """Voice gate raised for a low-quality query (QMF-lite).

    ``effective_floor = floor + qmf_k * (1 - query_quality)`` with the
    quality clamped to ``[0, 1]`` (the caller already clamps via
    :func:`_quality`). ``qmf_k`` is validated non-negative in settings, so
    the penalty is monotone: worse quality, higher gate. ``qmf_k = 0``
    (the default) returns the floor unchanged. This is a monotone penalty,
    not a trained calibration.
    """

    quality = min(1.0, max(0.0, float(query_quality)))
    return float(floor) + float(qmf_k) * (1.0 - quality)


def _rank(
    query: np.ndarray,
    centroids: dict[UUID, tuple[str, np.ndarray]],
    floor: float,
    margin: float,
    evidence: Evidence,
    asnorm_cohorts: dict[UUID, Sequence[np.ndarray]] | None = None,
) -> list[IdentityCandidate]:
    """Score every person by cosine similarity and gate the best one.

    Ordering is deterministic: score descending, then person name, then id.
    The margin is the top-1/top-2 gap over *distinct persons*; with fewer than
    two people it is satisfied by definition (``1.0``) and the floor alone
    decides. Only the top-1 candidate can be ``accepted``: a lower candidate
    passing the floor would still be contradicted by the better one.

    When ``asnorm_cohorts`` is supplied for voice evidence, each person's
    score is its AS-norm adjustment against that person's cohort (see
    :func:`_as_norm_score`) and ordering/gating use the adjusted scores;
    candidates without a usable cohort keep their raw cosine. Face
    evidence never takes cohorts, so face scores are always raw cosines.
    """

    if not centroids:
        return []
    scored_items: list[tuple[float, str, UUID]] = []
    for person_id, (person_name, centroid) in centroids.items():
        raw_score = float(np.dot(query, centroid))
        score = raw_score
        if evidence == "voice" and asnorm_cohorts is not None:
            cohort = asnorm_cohorts.get(person_id)
            if cohort is not None:
                score = _as_norm_score(raw_score, query, centroid, cohort)
        scored_items.append((score, person_name, person_id))
    scored = sorted(
        scored_items,
        key=lambda item: (-item[0], item[1], str(item[2])),
    )
    best = scored[0][0]
    second = scored[1][0] if len(scored) > 1 else None
    best_margin = 1.0 if second is None else best - second
    return [
        IdentityCandidate(
            person_id=person_id,
            person_name=person_name,
            score=score,
            margin=best_margin,
            accepted=index == 0 and score >= floor and best_margin >= margin,
            evidence=evidence,
        )
        for index, (score, person_name, person_id) in enumerate(scored)
    ]


def _unit(raw: Any, dimension: int | None = None) -> np.ndarray | None:
    """A finite, non-zero vector at ``dimension``, L2-normalised."""

    if not isinstance(raw, (list, tuple, np.ndarray)):
        return None
    try:
        vector = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if vector.ndim != 1 or vector.size == 0:
        return None
    if dimension is not None and vector.size != dimension:
        return None
    if not np.all(np.isfinite(vector)):
        return None
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        return None
    return vector / norm


def _quality(raw: Any) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return 0.0
    return min(1.0, max(0.0, float(raw)))


__all__ = [
    "ClusterSuggestion",
    "FaceSuggestion",
    "IdentityCandidate",
    "IdentityService",
    "IdentitySuggestions",
    "face_provenance_accepted",
]
