"""DB-free ratchets for service parts' explicit dependencies (OOP-07).

One table-driven guard replaces the six copy-pasted per-facade scanners: each
facade declares its parts, the modules that must not reach through a
``self._host``, the removed passthrough names and how to construct the parts
from fakes. Keeping a single table preserves the guard without six copies of
the same AST harness.
"""

from __future__ import annotations

import ast
import inspect
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast
from uuid import UUID

import pytest

from app.config import Settings
from app.core.protocols import ActiveSpeakerDetector, FaceDetector, FaceTrackData
from app.media.crops import ClusterChunk
from app.models.episode import Episode
from app.models.source import Source
from app.repositories.unit_of_work import UnitOfWork
from app.services.jobs import JobService
from app.services.jobs_chain import JobsChain
from app.services.jobs_reconcile import JobsReconcile
from app.services.jobs_routing import JobsRouting
from app.services.match_auto import MatchAuto
from app.services.match_enroll import MatchEnroll
from app.services.match_face import MatchFace
from app.services.match_mic import MatchMic
from app.services.match_reads import MatchReads
from app.services.match_seats import MatchSeats
from app.services.match_write import MatchWrite
from app.services.matches import MatchService
from app.services.task_catalog import TaskCatalog
from app.services.track_asd import TrackAsd
from app.services.track_audio import TrackAudio
from app.services.track_audit import TrackAudit
from app.services.track_diarize import TrackDiarize
from app.services.track_face_embed import TrackFaceEmbed
from app.services.track_faces import TrackFaces
from app.services.track_program_mix import TrackProgramMix
from app.services.track_reads import TrackReads
from app.services.track_resolution import TrackResolution
from app.services.track_voice_embed import TrackVoiceEmbed
from app.services.tracks import TrackService
from app.storage.base import ObjectStore
from app.storage.cache import WorkingSetCache
from tests.fakes import FakeObjectStore

SERVICES = Path("app/services")


@pytest.fixture(scope="session", autouse=True)
def migrated_database() -> None:
    """These checks are pure signature/source reads; skip conftest's PG migration."""


@dataclass(frozen=True)
class PartSpec:
    part: type
    required: frozenset[str] = frozenset({"uow"})
    forbidden: frozenset[str] = frozenset({"host"})
    keyword_only: frozenset[str] = frozenset()


PARTS = (
    # jobs
    PartSpec(JobsChain),
    PartSpec(JobsReconcile),
    PartSpec(JobsRouting),
    # match
    PartSpec(MatchWrite),
    PartSpec(MatchSeats),
    PartSpec(MatchFace),
    PartSpec(MatchMic),
    PartSpec(MatchAuto),
    PartSpec(
        MatchEnroll,
        required=frozenset({"uow", "reads", "require_known_cluster", "voiceprint_entries"}),
    ),
    # track
    PartSpec(TrackFaces),
    PartSpec(TrackFaceEmbed),
    PartSpec(TrackProgramMix),
    PartSpec(TrackDiarize),
    PartSpec(TrackAudit),
    PartSpec(TrackVoiceEmbed),
    PartSpec(TrackAsd),
    PartSpec(
        TrackAudio,
        required=frozenset(),
        forbidden=frozenset({"host", "uow", "datasets_dir"}),
        keyword_only=frozenset({"store", "cache"}),
    ),
    PartSpec(TrackResolution, keyword_only=frozenset({"reads", "store"})),
)

# Modules that must stay free of host reaches (and never import the facade).
SOURCES: dict[str, frozenset[str]] = {
    "jobs_chain": frozenset({"_host"}),
    "jobs_reconcile": frozenset({"_host"}),
    "jobs_routing": frozenset({"_host"}),
    "match_write": frozenset({"_host"}),
    "match_seats": frozenset({"_host"}),
    "match_face": frozenset({"_host"}),
    "match_mic": frozenset({"_host"}),
    "match_auto": frozenset({"_host"}),
    "match_enroll": frozenset({"_host"}),
    "track_faces": frozenset({"_host"}),
    "track_face_embed": frozenset({"_host"}),
    "track_program_mix": frozenset({"_host"}),
    "track_diarize": frozenset({"_host"}),
    "track_audit": frozenset({"_host"}),
    "track_voice_embed": frozenset({"_host"}),
    "track_asd": frozenset({"_host"}),
    "track_audio": frozenset({"_host", "_uow", "_datasets_dir"}),
    "track_resolution": frozenset({"_host"}),
}

# Facade methods that moved onto parts: the facade must not grow them back.
REMOVED_PASSTHROUGHS: dict[type, tuple[str, ...]] = {
    JobService: (
        "_cancel_chain_children",
        "_ensure_chain_started",
        "_enqueue_stage_row",
        "_face_identity_available",
        "_missing_required_params",
        "_pump_chain_root",
        "_resolve_chain_stages",
        "_resume_failed_stage",
        "_resume_target",
        "_stage_row_for",
        "_stamp_enqueued",
    ),
    MatchService: (
        "_apply_derived_seats",
        "_carryover_template",
        "_cluster_overview",
        "_enrolled_centroids",
        "_face_grouping",
        "_face_overview",
        "_face_suggestions",
        "_group_by_key",
        "_group_containing",
        "_lock_episode",
        "_mic_cluster_by_person",
        "_record_event",
        "_refresh_attribution",
        "_refresh_speaker_audit",
        "_refresh_speaker_resolution",
        "_representative",
        "_require_known_cluster",
        "_sync_faceprint",
        "_voiceprint_entries",
    ),
}

# Deprecated one-line delegators on the facade: the set may shrink as callers
# migrate to parts, never grow.
TRACK_PRIVATE_DELEGATOR_CEILING = 51


def test_part_constructors_take_explicit_dependencies() -> None:
    for spec in PARTS:
        params = inspect.signature(spec.part.__init__).parameters
        for name in spec.forbidden:
            assert name not in params, (spec.part.__name__, name)
        for name in spec.required:
            assert name in params, (spec.part.__name__, name)
        for name in spec.keyword_only:
            assert params[name].kind is inspect.Parameter.KEYWORD_ONLY, (spec.part.__name__, name)


def test_part_modules_have_no_host_reaches_or_tracks_import() -> None:
    offenders: list[tuple[str, int, str]] = []
    for module, forbidden in SOURCES.items():
        path = SERVICES / f"{module}.py"
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "self"
                and node.attr in forbidden
            ):
                offenders.append((module, node.lineno, node.attr))
            if isinstance(node, ast.ImportFrom) and node.module == "app.services.tracks":
                offenders.append((module, node.lineno, "imports app.services.tracks"))
    assert offenders == []
    # The host wires TrackAudio's collaborators as keywords, not positionally.
    host = ast.parse((SERVICES / "tracks.py").read_text(encoding="utf-8"))
    calls = [
        node
        for node in ast.walk(host)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "TrackAudio"
    ]
    assert len(calls) == 1
    call = calls[0]
    assert call.args == []
    keywords = {keyword.arg: keyword.value for keyword in call.keywords}
    assert set(keywords) == {"store", "cache"}
    for name in ("store", "cache"):
        value = keywords[name]
        assert isinstance(value, ast.Attribute)
        assert value.attr == f"_{name}"
        assert isinstance(value.value, ast.Name)
        assert value.value.id == "self"


def test_facade_passthroughs_are_removed() -> None:
    for facade, names in REMOVED_PASSTHROUGHS.items():
        for name in names:
            assert not hasattr(facade, name), (facade.__name__, name)
    private = [
        name for name in vars(TrackService) if name.startswith("_") and not name.startswith("__")
    ]
    assert len(private) <= TRACK_PRIVATE_DELEGATOR_CEILING


async def _workspace_ref(episode: Episode, sources: Sequence[Source]) -> tuple[Path, str]:
    return Path(), ""


def _detector() -> FaceDetector:
    raise AssertionError("not constructed")


def _scorer(
    providers: dict[UUID, Callable[[Sequence[FaceTrackData]], Iterable[ClusterChunk]]],
) -> ActiveSpeakerDetector:
    raise AssertionError("not constructed")


async def _analysis(name: str, payload: Any, *, root: Path, workspace_prefix: str | None) -> None:
    return None


def _jobs_parts() -> list[tuple[object, type]]:
    async def create(*args: Any, **kwargs: Any) -> Any:
        return object()

    async def mark_running(job_id: UUID) -> bool:
        return True

    async def mark_failed(job_id: UUID, message: str) -> bool:
        return True

    routing = JobsRouting(
        cast(UnitOfWork, object()),
        catalog=cast(TaskCatalog, object()),
        settings=cast(Settings, object()),
    )
    chain = JobsChain(
        cast(UnitOfWork, object()),
        catalog=cast(TaskCatalog, object()),
        routing=routing,
        create=create,
        mark_running=mark_running,
    )
    reconcile = JobsReconcile(
        cast(UnitOfWork, object()),
        chain=chain,
        routing=routing,
        catalog=cast(TaskCatalog, object()),
        mark_failed=mark_failed,
    )
    return [(routing, JobsRouting), (chain, JobsChain), (reconcile, JobsReconcile)]


def _match_parts() -> list[tuple[object, type]]:
    uow = cast(UnitOfWork, object())
    reads = cast(MatchReads, object())
    store = cast(ObjectStore, object())
    write = MatchWrite(uow, store=store, reads=reads)
    seats = MatchSeats(uow, reads=reads, write=write)
    face = MatchFace(uow, reads=reads, write=write, seats=seats)
    mic = MatchMic(uow, reads=reads, write=write)
    auto = MatchAuto(uow, reads=reads, write=write, seats=seats, face=face)
    return [
        (write, MatchWrite),
        (seats, MatchSeats),
        (face, MatchFace),
        (mic, MatchMic),
        (auto, MatchAuto),
    ]


def _match_enroll_parts() -> list[tuple[object, type]]:
    class FakeReads:
        async def require_episode(self, episode_id: UUID) -> object:
            return object()

    async def require_known_cluster(episode_id: UUID, cluster: str) -> None:
        return None

    async def voiceprint_entries(episode_id: UUID) -> list[dict[str, Any]]:
        return []

    part = MatchEnroll(
        cast(UnitOfWork, object()),
        reads=cast(MatchReads, FakeReads()),
        require_known_cluster=require_known_cluster,
        voiceprint_entries=voiceprint_entries,
    )
    return [(part, MatchEnroll)]


def _track_parts() -> list[tuple[object, type]]:
    uow = cast(UnitOfWork, object())
    store = cast(ObjectStore, object())
    cache = cast(WorkingSetCache, object())
    reads = cast(TrackReads, object())
    audio = cast(TrackAudio, object())
    faces = TrackFaces(
        uow,
        store=store,
        cache=cache,
        reads=reads,
        workspace_ref=_workspace_ref,
        make_detector=_detector,
        sample_frames=lambda *args, **kwargs: [],
        write_thumbnail=lambda *args, **kwargs: None,
    )
    face_embed = TrackFaceEmbed(
        uow,
        store=store,
        cache=cache,
        reads=reads,
        make_face_embedder=lambda: object(),
        make_detector=_detector,
        read_frame=lambda *args, **kwargs: None,
        face_crop=lambda *args, **kwargs: None,
        laplacian_variance=lambda *args, **kwargs: 0.0,
    )
    program_mix = TrackProgramMix(
        uow,
        store=store,
        reads=reads,
        audio=audio,
        workspace_ref=_workspace_ref,
        decode_audio=lambda *args, **kwargs: None,
    )
    audit = TrackAudit(
        uow,
        store=store,
        cache=cache,
        reads=reads,
        audio=audio,
        workspace_ref=_workspace_ref,
        decode_audio=lambda *args, **kwargs: None,
        audit_min_detected_speech_s=lambda: 10.0,
    )
    resolution = cast(TrackResolution, object())
    diarize = TrackDiarize(
        uow,
        store=store,
        cache=cache,
        reads=reads,
        audio=audio,
        workspace_ref=_workspace_ref,
        make_diarizer=lambda: object(),
        decode_audio=lambda *args, **kwargs: None,
        audit=audit,
        resolution=resolution,
    )
    voice_embed = TrackVoiceEmbed(
        uow,
        store=store,
        cache=cache,
        reads=reads,
        audio=audio,
        workspace_ref=_workspace_ref,
        make_voice_embedder=lambda: object(),
        decode_audio=lambda *args, **kwargs: None,
        write_analysis=_analysis,
        source_for_cluster=lambda sources, cluster: None,
    )
    asd = TrackAsd(
        uow,
        store=store,
        cache=cache,
        datasets_dir=Path(),
        reads=reads,
        workspace_ref=_workspace_ref,
        make_asd_scorer=_scorer,
        probe_async=lambda *args, **kwargs: None,
        make_track_cluster_provider=lambda *args, **kwargs: None,
        decode_audio_async=lambda *args, **kwargs: None,
        write_analysis=_analysis,
    )
    return [
        (faces, TrackFaces),
        (face_embed, TrackFaceEmbed),
        (program_mix, TrackProgramMix),
        (diarize, TrackDiarize),
        (audit, TrackAudit),
        (voice_embed, TrackVoiceEmbed),
        (asd, TrackAsd),
    ]


def _track_audio_parts(tmp_path: Path) -> list[tuple[object, type]]:
    store = FakeObjectStore()
    cache = WorkingSetCache(tmp_path / "cache", max_bytes=1 << 20)
    audio = TrackAudio(store=store, cache=cache)
    assert audio._store is store
    assert audio._cache is cache
    return [(audio, TrackAudio)]


def _track_resolution_parts() -> list[tuple[object, type]]:
    store = FakeObjectStore()
    reads = TrackReads(cast(UnitOfWork, object()), store=store)
    resolution = TrackResolution(cast(UnitOfWork, object()), reads=reads, store=store)
    assert resolution._reads is reads
    assert resolution._store is store
    return [(resolution, TrackResolution)]


BUILDERS: tuple[Callable[[Path], list[tuple[object, type]]], ...] = (
    lambda _tmp_path: _jobs_parts(),
    lambda _tmp_path: _match_parts(),
    lambda _tmp_path: _match_enroll_parts(),
    lambda _tmp_path: _track_parts(),
    _track_audio_parts,
    lambda _tmp_path: _track_resolution_parts(),
)


def test_parts_construct_without_a_host(tmp_path: Path) -> None:
    for build in BUILDERS:
        for part, expected in build(tmp_path):
            assert isinstance(part, expected)
