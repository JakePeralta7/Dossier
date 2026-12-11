"""Phase 0 scoreboard for one episode: verification, consistency and ASD linkage.

Loads an episode's turns, face tracks, per-person voiceprints/faceprints
(the show gallery) and the ``analysis/voiceprints.json`` / ``asd.json``
artifacts through the existing repositories and services, scores the
labelled queries with the pure helpers in ``app/services/scoreboard.py``,
and writes one JSON report. No biometric vector is ever written to the
report or to stderr: only labels, cluster/track ids, counts and scores.

Labels come from confirmed ``person_match`` rows (person name per speaker
cluster, per linked face track, and per that track's face cluster) merged
under any ``--labels`` JSON document (confirmed labels win on conflict)::

    {"voice": {"mic:moran": "moran"}, "face": {"<face-cluster>": "<person>"}}

Voice/face label values must be enrolled roster person names: the gallery
centroids are keyed by person name. CLI labels are defined per cluster, so
the report carries ``label_map_consistency`` (with an explicit caveat), not
cluster purity: purity would need per-item labels independent of cluster
identity, which this CLI does not have — the pure
:func:`app.services.scoreboard.cluster_purity` helper remains for such
assignments. A section that cannot be measured
(no labels, no gallery, no artifact, single-class trials) is reported as
``"status": "skipped"`` with explicit ``skipped`` reasons mirroring
``IdentityService`` — never with fabricated metrics. A skipped section is
not a crash::

    uv run python tools/eval_episode.py <episode-uuid>
    uv run python tools/eval_episode.py <episode-uuid> --labels labels.json --out report.json

Exit codes: 0 = report written (sections may be skipped), 2 = bad
arguments/labels, episode not found, or episode data could not be loaded.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, cast
from uuid import UUID

from app.services.scoreboard import (
    P_TARGET,
    LabelMaps,
    asd_turn_link_summary,
    build_verification_trials,
    centroids_from_gallery,
    cluster_purity_details,
    parse_labels,
    unit_vector,
    verification_summary,
)

if TYPE_CHECKING:
    from app.storage.base import ObjectStore

# Skip reasons shared with IdentityService where the concept is the same, so
# the scoreboard and the suggester describe a missing input identically.
SKIP_NO_TURNS = "no current turns"
SKIP_NO_VOICEPRINTS = "missing voiceprints.json"
SKIP_NO_ENTRIES = "no voiceprint entries"
SKIP_NO_SHOW_VOICEPRINTS = "no show voiceprints"
SKIP_FACE_NOT_CONFIGURED = "face identity not configured"
SKIP_NO_FACEPRINTS = "no faceprints"
SKIP_TRACK_WITHOUT_EMBEDDING = "track without embedding"
SKIP_TRACK_MODEL_MISMATCH = "track embedding model mismatch"
SKIP_UNLABELED = "unlabeled: no confirmed person_match labels and no --labels entries"


@dataclass(frozen=True, slots=True)
class TurnRow:
    """One speaker turn copied out of the ORM before the session closes."""

    cluster: str
    face_track_id: str | None = None
    asd_score: float | None = None


@dataclass(frozen=True, slots=True)
class FaceTrackRow:
    """One face track copied out of the ORM (embedding included, never reported)."""

    id: str
    cluster: str
    embedding: tuple[float, ...] | None = None
    embedding_model: str | None = None
    embedding_dim: int | None = None


def load_labels_file(path: Path) -> LabelMaps:
    """Read and validate a ``--labels`` JSON file (content is never echoed)."""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"cannot read labels file {path}") from exc
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"labels file {path} is not valid JSON") from exc
    return parse_labels(payload)


def _add_reason(reasons: list[str], reason: str) -> None:
    if reason not in reasons:
        reasons.append(reason)


def _verification_section(
    *,
    centroids: Mapping[str, tuple[float, ...]],
    queries: Sequence[tuple[str, Sequence[float]]],
    skipped: list[str],
    p_target: float,
) -> dict[str, Any]:
    """One evidence section: metrics when both trial classes exist, else skipped."""
    trials = build_verification_trials(centroids, queries)
    reasons = list(dict.fromkeys(skipped))
    section: dict[str, Any] = {
        "n_centroids": len(centroids),
        "n_queries": len(queries),
        "n_target": len(trials.target),
        "n_non_target": len(trials.non_target),
        "skipped_pairs": trials.skipped_pairs,
    }
    if centroids and queries and trials.available:
        section["status"] = "ok"
        section["skipped"] = reasons
        section.update(verification_summary(trials.target, trials.non_target, p_target=p_target))
        return section
    if centroids and queries:
        if not trials.target:
            _add_reason(reasons, "insufficient trials: no target trials")
        if not trials.non_target:
            _add_reason(reasons, "insufficient trials: no non-target trials")
    if not reasons:
        _add_reason(reasons, "not evaluable")
    section["status"] = "skipped"
    section["skipped"] = reasons
    return section


def _consistency_value(assignments: Iterable[tuple[str, str]]) -> tuple[float | None, int]:
    """Majority share of resolved labels per cluster, for the consistency field.

    Named consistency, not purity: CLI labels are a function of cluster (see
    the module docstring), so this only detects conflicting per-track labels.
    """
    details = cluster_purity_details(assignments)
    value = details["purity"]
    return (value if isinstance(value, float) else None), int(cast(int, details["n_items"]))


def build_report(
    episode_id: str,
    *,
    turns: Sequence[TurnRow],
    face_tracks: Sequence[FaceTrackRow],
    voice_entries: Sequence[Mapping[str, Any]] | None,
    voice_gallery: Mapping[str, Iterable[Sequence[float]]],
    face_gallery: Mapping[str, Iterable[Sequence[float]]],
    labels: LabelMaps,
    face_labels_by_track: Mapping[str, str] | None = None,
    voice_model: str | None = None,
    voice_dimension: int | None = None,
    face_model: str | None = None,
    face_configured: bool = True,
    asd_present: bool = False,
    asd_error: str | None = None,
    voiceprint_error: str | None = None,
    p_target: float = P_TARGET,
) -> dict[str, Any]:
    """Assemble the JSON report from already-loaded plain data (no I/O).

    This is the testable core of the CLI: the loader copies DB/store rows
    into :class:`TurnRow`/:class:`FaceTrackRow`, gallery mappings keyed by
    person name, raw ``voiceprints.json`` entries and merged labels, then
    delegates here.
    """
    by_track = dict(face_labels_by_track or {})

    # ------------------------------------------------------------------ voice
    voice_skipped: list[str] = []
    if not turns:
        _add_reason(voice_skipped, SKIP_NO_TURNS)
    if voice_entries is None:
        _add_reason(voice_skipped, voiceprint_error or SKIP_NO_VOICEPRINTS)
    elif not voice_entries:
        _add_reason(voice_skipped, SKIP_NO_ENTRIES)
    if not labels.voice:
        _add_reason(voice_skipped, SKIP_UNLABELED)
    voice_centroids = centroids_from_gallery(voice_gallery)
    if not voice_centroids:
        _add_reason(voice_skipped, SKIP_NO_SHOW_VOICEPRINTS)

    turn_clusters = {turn.cluster for turn in turns}
    voice_queries: list[tuple[str, Sequence[float]]] = []
    for entry in voice_entries or []:
        cluster = entry.get("cluster")
        if not isinstance(cluster, str) or not cluster:
            continue
        true_label = labels.voice.get(cluster)
        if true_label is None:
            continue
        if cluster not in turn_clusters:
            _add_reason(voice_skipped, f"stale cluster {cluster!r}: no speaker turns")
            continue
        entry_model = entry.get("model")
        if voice_model is not None and entry_model != voice_model:
            _add_reason(
                voice_skipped,
                f"cluster {cluster!r}: voiceprint model {entry_model!r} "
                f"is not the configured {voice_model!r}",
            )
            continue
        dimension = entry.get("dim")
        if voice_dimension is not None and (
            isinstance(dimension, bool)
            or not isinstance(dimension, int)
            or dimension != voice_dimension
        ):
            _add_reason(
                voice_skipped,
                f"cluster {cluster!r}: voiceprint dimension {dimension!r} is not {voice_dimension}",
            )
            continue
        raw_vector = entry.get("vector")
        if not isinstance(raw_vector, (list, tuple)) or unit_vector(raw_vector) is None:
            _add_reason(voice_skipped, f"cluster {cluster!r}: voiceprint has no usable vector")
            continue
        voice_queries.append((true_label, cast(Sequence[float], raw_vector)))
    if labels.voice and voice_entries and not voice_queries:
        _add_reason(voice_skipped, "no usable labelled voiceprint entries")
    voice_section = _verification_section(
        centroids=voice_centroids,
        queries=voice_queries,
        skipped=voice_skipped,
        p_target=p_target,
    )
    voice_consistency, n_labelled_turns = _consistency_value(
        (turn.cluster, labels.voice[turn.cluster]) for turn in turns if turn.cluster in labels.voice
    )
    voice_section["label_map_consistency"] = {
        "value": voice_consistency,
        "n_labelled_turns": n_labelled_turns,
        "caveat": (
            "voice labels are a function of cluster by construction, so this "
            "is a label-map consistency check (1.0 whenever any turn is "
            "labelled), not cluster purity against independent per-item "
            "ground truth"
        ),
    }
    voice_section["n_labelled_turns"] = n_labelled_turns

    # ------------------------------------------------------------------- face
    face_skipped: list[str] = []
    if not face_configured:
        _add_reason(face_skipped, SKIP_FACE_NOT_CONFIGURED)
    if not labels.face and not by_track:
        _add_reason(face_skipped, SKIP_UNLABELED)
    face_centroids = centroids_from_gallery(face_gallery)
    if face_configured and not face_centroids:
        _add_reason(face_skipped, SKIP_NO_FACEPRINTS)

    def face_label(track: FaceTrackRow) -> str | None:
        return by_track.get(track.id) or labels.face.get(track.cluster)

    # Face provenance mirrors IdentityService exactly (including the legacy
    # None-model rule and the raw-width dimension check): reuse its helper
    # rather than re-deriving the rule here. A ``face_model`` of None means
    # the caller supplied no configured backend, so no gate is applied
    # (the loader always passes the configured backend; the not-configured
    # case is already an explicit skip reason above).
    provenance_accepted = None
    if face_model is not None:
        from app.services.identity import face_provenance_accepted

        provenance_accepted = face_provenance_accepted

    face_queries: list[tuple[str, Sequence[float]]] = []
    face_assignments: list[tuple[str, str]] = []
    for track in face_tracks:
        true_label = face_label(track)
        if true_label is None:
            continue
        face_assignments.append((track.cluster, true_label))
        if provenance_accepted is not None and not provenance_accepted(
            track.embedding_model, face_model, track.embedding_dim
        ):
            _add_reason(face_skipped, SKIP_TRACK_MODEL_MISMATCH)
            continue
        if track.embedding is None:
            _add_reason(face_skipped, SKIP_TRACK_WITHOUT_EMBEDDING)
            continue
        face_queries.append((true_label, track.embedding))
    if (labels.face or by_track) and face_tracks and not face_queries:
        _add_reason(face_skipped, "no usable labelled face tracks")
    face_section = _verification_section(
        centroids=face_centroids,
        queries=face_queries,
        skipped=face_skipped,
        p_target=p_target,
    )
    face_consistency, n_labelled_tracks = _consistency_value(face_assignments)
    face_section["label_map_consistency"] = {
        "value": face_consistency,
        "n_labelled_tracks": n_labelled_tracks,
        "caveat": (
            "face labels are mostly a function of face cluster, so this is "
            "a label-map consistency check, not cluster purity against "
            "independent per-item ground truth; only conflicting "
            "track-specific labels within one face cluster can move it "
            "below 1.0"
        ),
    }
    face_section["n_labelled_tracks"] = n_labelled_tracks

    # -------------------------------------------------------------------- ASD
    asd_skipped: list[str] = []
    if not asd_present:
        _add_reason(asd_skipped, asd_error or "missing asd.json")
    if not labels.voice:
        _add_reason(asd_skipped, "unlabeled: no voice labels for its turns")
    if not labels.face and not by_track:
        _add_reason(asd_skipped, "unlabeled: no face labels for its linked tracks")
    track_by_id = {track.id: track for track in face_tracks}
    links: list[tuple[str | None, str | None]] = []
    linked_turns = 0
    for turn in turns:
        expected = labels.voice.get(turn.cluster)
        linked_label: str | None = None
        if turn.face_track_id is not None:
            linked_track = track_by_id.get(turn.face_track_id)
            if linked_track is not None:
                # A DB link exists even when no face label resolves it yet;
                # keep that distinct from the summary's label-resolved count.
                linked_turns += 1
                linked_label = face_label(linked_track)
        links.append((expected, linked_label))
    scored_turns = sum(1 for turn in turns if turn.asd_score is not None)
    asd_summary = asd_turn_link_summary(links)
    evaluable = (
        asd_present
        and bool(labels.voice)
        and bool(labels.face or by_track)
        and int(cast(int, asd_summary["n_evaluated"])) > 0
    )
    if evaluable:
        asd_section: dict[str, Any] = {
            "status": "ok",
            "skipped": [],
            **asd_summary,
            "n_linked_turns": linked_turns,
            "n_scored_turns": scored_turns,
        }
    else:
        if int(cast(int, asd_summary["n_evaluated"])) == 0:
            _add_reason(asd_skipped, "no evaluable turns")
        # Skipped: emit only raw counts. accuracy/link_rate/n_correct/
        # n_linked are label-resolved rates that would read 0 purely
        # because labels (or the artifact) are absent, so they are omitted
        # rather than nulled alongside real numbers.
        asd_section = {
            "status": "skipped",
            "skipped": asd_skipped,
            "n_evaluated": asd_summary["n_evaluated"],
            "n_linked_turns": linked_turns,
            "n_scored_turns": scored_turns,
        }

    return {
        "episode_id": episode_id,
        "p_target": float(p_target),
        "labels": {
            "voice": dict(sorted(labels.voice.items())),
            "face": dict(sorted(labels.face.items())),
        },
        "voice": voice_section,
        "face": face_section,
        "asd": asd_section,
        "counts": {
            "turns": len(turns),
            "face_tracks": len(face_tracks),
            "voiceprint_entries": len(voice_entries) if voice_entries is not None else None,
        },
    }


def _group_gallery(
    rows: Iterable[tuple[UUID, str, Sequence[float]]],
) -> dict[str, list[tuple[float, ...]]]:
    grouped: dict[str, list[tuple[float, ...]]] = {}
    for _person_id, person_name, embedding in rows:
        grouped.setdefault(person_name, []).append(tuple(float(v) for v in embedding))
    return grouped


def _read_all(stream: BinaryIO) -> bytes:
    chunks: list[bytes] = []
    while chunk := stream.read(1024 * 1024):
        chunks.append(chunk)
    return b"".join(chunks)


async def _asd_artifact_state(store: ObjectStore, prefix: str) -> tuple[bool, str | None]:
    """``(present, reason)`` for ``analysis/asd.json``; file contents never echoed."""
    from app.core.exceptions import StorageError, StorageNotFoundError
    from app.services.paths import analysis_key

    key = analysis_key(prefix, "asd.json")
    try:
        if await store.head(key) is None:
            return False, "missing asd.json"
        streamed = await store.get_stream(key)
    except StorageNotFoundError:
        return False, "missing asd.json"
    except StorageError:
        return False, "object storage unavailable while reading asd.json"
    try:
        data = await asyncio.to_thread(_read_all, streamed.stream)
    finally:
        with contextlib.suppress(Exception):
            streamed.stream.close()
    try:
        payload = json.loads(data.decode("utf-8"))
    except UnicodeDecodeError, json.JSONDecodeError:
        return False, "analysis/asd.json is not valid JSON"
    if not isinstance(payload, dict):
        return False, "analysis/asd.json is malformed"
    if payload.get("error") is not None:
        return False, "analysis/asd.json records a failed ASD run"
    return True, None


async def _load_report(
    episode_id: UUID, file_labels: LabelMaps, *, p_target: float
) -> dict[str, Any]:
    """Load one episode via the existing repositories/services and build the report."""
    from app.checks import expected_embedding_dimension
    from app.config import settings
    from app.core.exceptions import InvalidOperationError, StorageError
    from app.db.session import SessionFactory
    from app.models.episode import Episode
    from app.repositories.episode import SourceRepository
    from app.repositories.person import (
        FaceprintRepository,
        PersonRepository,
        VoiceprintRepository,
    )
    from app.repositories.track import (
        FaceTrackRepository,
        PersonMatchRepository,
        SpeakerTurnRepository,
    )
    from app.repositories.unit_of_work import UnitOfWork
    from app.services.paths import resolve_workspace_prefix
    from app.services.voiceprints import load_voiceprint_entries_from_store
    from app.storage import datasets_store

    async with SessionFactory() as session, UnitOfWork(session) as uow:
        episode = await uow.repository(Episode).require(episode_id)
        sources = await uow.repo(SourceRepository).list_for_episode(episode_id)
        turn_models = await uow.repo(SpeakerTurnRepository).list_for_episode(episode_id)
        track_models = await uow.repo(FaceTrackRepository).list_for_episode(episode_id)
        matches = await uow.repo(PersonMatchRepository).list_for_episode(episode_id)

        person_ids = {
            match.person_id for match in matches if match.confirmed and match.person_id is not None
        }
        people = await uow.repo(PersonRepository).list_by_ids(person_ids)
        person_names = {person.id: person.name for person in people}

        voice_rows = await uow.repo(VoiceprintRepository).list_for_show(
            episode.show_id, settings.voice_backend
        )
        face_configured = settings.face_embed_backend is not None
        face_rows = (
            await uow.repo(FaceprintRepository).list_for_show(
                episode.show_id, settings.face_embed_backend or ""
            )
            if face_configured
            else []
        )

        turns = [
            TurnRow(
                cluster=turn.cluster,
                face_track_id=str(turn.face_track_id) if turn.face_track_id else None,
                asd_score=float(turn.asd_score) if turn.asd_score is not None else None,
            )
            for turn in turn_models
        ]
        face_tracks = [
            FaceTrackRow(
                id=str(track.id),
                cluster=track.cluster,
                embedding=tuple(float(v) for v in track.embedding)
                if track.embedding is not None
                else None,
                embedding_model=track.embedding_model,
                embedding_dim=track.embedding_dim,
            )
            for track in track_models
        ]

        confirmed_voice: dict[str, str] = {}
        face_by_track: dict[str, str] = {}
        for match in matches:
            if not match.confirmed or match.person_id is None:
                continue
            name = person_names.get(match.person_id)
            if name is None:
                continue
            confirmed_voice[match.cluster] = name
            if match.face_track_id is not None:
                face_by_track[str(match.face_track_id)] = name
        track_cluster = {track.id: track.cluster for track in face_tracks}
        confirmed_face: dict[str, str] = {}
        ambiguous_face_clusters: set[str] = set()
        for track_id, name in face_by_track.items():
            cluster = track_cluster.get(track_id)
            if cluster is None or cluster in ambiguous_face_clusters:
                continue
            existing = confirmed_face.get(cluster)
            if existing is not None and existing != name:
                del confirmed_face[cluster]
                ambiguous_face_clusters.add(cluster)
            else:
                confirmed_face[cluster] = name

        merged_labels = LabelMaps(
            voice={**file_labels.voice, **confirmed_voice},
            face={**file_labels.face, **confirmed_face},
        )

        voice_entries: list[dict[str, Any]] | None = None
        voiceprint_error: str | None = None
        asd_present: bool = False
        asd_error: str | None = "missing asd.json"
        try:
            store = datasets_store(settings)
        except StorageError:
            store = None
        if store is not None:
            try:
                prefix = await resolve_workspace_prefix(store, episode, sources)
            except InvalidOperationError:
                prefix = None
            except StorageError:
                prefix = None
                voiceprint_error = "object storage unavailable while reading voiceprints.json"
            if prefix is not None:
                try:
                    voice_entries = await load_voiceprint_entries_from_store(store, prefix)
                except InvalidOperationError as exc:
                    voiceprint_error = str(exc)
                except StorageError:
                    voiceprint_error = "object storage unavailable while reading voiceprints.json"
                asd_present, asd_error = await _asd_artifact_state(store, prefix)

        return build_report(
            str(episode_id),
            turns=turns,
            face_tracks=face_tracks,
            voice_entries=voice_entries,
            voice_gallery=_group_gallery((pid, name, emb) for pid, name, emb in voice_rows),
            face_gallery=_group_gallery((pid, name, emb) for pid, name, emb in face_rows),
            labels=merged_labels,
            face_labels_by_track=face_by_track,
            voice_model=settings.voice_backend,
            voice_dimension=expected_embedding_dimension("voice"),
            face_model=settings.face_embed_backend,
            face_configured=face_configured,
            asd_present=asd_present,
            asd_error=asd_error,
            voiceprint_error=voiceprint_error,
            p_target=p_target,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tools/eval_episode.py")
    parser.add_argument("episode_id", help="episode UUID to score")
    parser.add_argument(
        "--labels",
        type=Path,
        default=None,
        help='JSON label file: {"voice": {"<cluster>": "<person>"}, '
        '"face": {"<cluster>": "<person>"}}',
    )
    parser.add_argument("--out", type=Path, default=None, help="write the JSON report here")
    parser.add_argument(
        "--p-target",
        type=float,
        default=P_TARGET,
        help=f"target-trial prior for minDCF (default {P_TARGET})",
    )
    args = parser.parse_args(argv)

    try:
        episode_id = UUID(args.episode_id)
    except ValueError:
        parser.error(f"episode_id is not a UUID: {args.episode_id!r}")
    if not 0.0 < args.p_target < 1.0:
        parser.error("--p-target must be in (0, 1)")

    try:
        file_labels = load_labels_file(args.labels) if args.labels else LabelMaps()
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    from app.core.exceptions import NotFoundError

    try:
        report = asyncio.run(_load_report(episode_id, file_labels, p_target=args.p_target))
    except NotFoundError:
        print(f"episode not found: {episode_id}", file=sys.stderr)
        return 2
    except Exception:  # noqa: BLE001 - CLI boundary: no DSN/secret-bearing text escapes
        print(
            "could not load episode data; check the database configuration and reachability",
            file=sys.stderr,
        )
        return 2

    rendered = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.out is not None:
        try:
            args.out.write_text(rendered, encoding="utf-8", newline="\n")
        except OSError as exc:
            print(f"cannot write report to {args.out}: {exc.filename or 'path'}", file=sys.stderr)
            return 2
        print(f"wrote {args.out}")
    else:
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    sys.exit(main())
