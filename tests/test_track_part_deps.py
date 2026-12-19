"""DB-free ratchets for TrackService parts' explicit dependencies (OOP-07)."""

from __future__ import annotations

import ast
import inspect
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any, cast
from uuid import UUID

from app.core.protocols import ActiveSpeakerDetector, FaceDetector, FaceTrackData
from app.media.crops import ClusterChunk
from app.models.episode import Episode
from app.models.source import Source
from app.repositories.unit_of_work import UnitOfWork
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

PARTS = (
    TrackFaces,
    TrackFaceEmbed,
    TrackProgramMix,
    TrackDiarize,
    TrackAudit,
    TrackVoiceEmbed,
    TrackAsd,
)
SOURCES = tuple(
    Path("app/services") / f"{name}.py"
    for name in (
        "track_faces",
        "track_face_embed",
        "track_program_mix",
        "track_diarize",
        "track_audit",
        "track_voice_embed",
        "track_asd",
    )
)


def test_constructors_take_explicit_dependencies() -> None:
    for part in PARTS:
        params = inspect.signature(part.__init__).parameters
        assert "host" not in params, part.__name__
        assert "uow" in params, part.__name__


def test_no_host_attribute_remains() -> None:
    offenders: list[tuple[str, int]] = []
    for source in SOURCES:
        tree = ast.parse(source.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "self"
                and node.attr == "_host"
            ):
                offenders.append((str(source), node.lineno))
    assert offenders == []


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


def test_private_delegators_do_not_grow() -> None:
    # Deprecated one-line delegators on the facade: the set may shrink as
    # callers migrate to parts, never grow.
    private = [
        name for name in vars(TrackService) if name.startswith("_") and not name.startswith("__")
    ]
    assert len(private) <= 51


def test_parts_construct_without_a_host() -> None:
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
    assert isinstance(faces, TrackFaces)
    assert isinstance(face_embed, TrackFaceEmbed)
    assert isinstance(program_mix, TrackProgramMix)
    assert isinstance(diarize, TrackDiarize)
    assert isinstance(audit, TrackAudit)
    assert isinstance(voice_embed, TrackVoiceEmbed)
    assert isinstance(asd, TrackAsd)
