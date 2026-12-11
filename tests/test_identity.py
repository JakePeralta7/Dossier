"""Advisory identity suggestions: ranking, scoping, thresholds and the API.

Every test runs in the savepoint-bound session from ``conftest``; ``settings``
is patched per test so the backend names and gates are explicit.
"""

from __future__ import annotations

import json
import math
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from uuid import UUID

import numpy as np
import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import func, select

from app.api.deps import get_identity_service, get_uow
from app.config import settings
from app.core.exceptions import ConflictError, InvalidOperationError
from app.core.ids import new_uuid7
from app.main import app
from app.models.episode import Episode
from app.models.face_track import FaceTrack
from app.models.faceprint import Faceprint
from app.models.model import Model
from app.models.person import Person
from app.models.person_match import PersonMatch
from app.models.show import Show
from app.models.speaker_turn import SpeakerTurn
from app.models.voiceprint import Voiceprint
from app.repositories.episode import SourceRepository
from app.repositories.person import FaceprintRepository, VoiceprintRepository
from app.repositories.track import FaceTrackRepository, SpeakerTurnRepository
from app.repositories.unit_of_work import UnitOfWork
from app.services.identity import (
    SKIP_TRACK_MODEL_MISMATCH,
    IdentityService,
    IdentitySuggestions,
    _as_norm_score,
    _effective_floor,
    _rank,
)
from app.services.matches import MatchService
from app.services.pensieve import PensieveExportService
from app.services.thresholds import resolve_face_thresholds, resolve_match_thresholds
from tests.fakes import FakeObjectStore

MODEL = "test-voice"
FACE_MODEL = "test-face"


# --------------------------------------------------------------------------- fixtures


@pytest.fixture(autouse=True)
def _settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "voice_backend", MODEL)
    monkeypatch.setattr(settings, "face_embed_backend", FACE_MODEL)
    monkeypatch.setattr(settings, "match_floor", 0.65)
    monkeypatch.setattr(settings, "match_margin", 0.06)
    monkeypatch.setattr(settings, "face_match_floor", None)
    monkeypatch.setattr(settings, "face_match_margin", None)
    # Voice calibration ships default-off; pin it so an ambient env cannot
    # change the expectations of the raw-cosine tests.
    monkeypatch.setattr(settings, "voice_asnorm", False)
    monkeypatch.setattr(settings, "voice_qmf_k", 0.0)


# --------------------------------------------------------------------------- builders


async def _show(uow: UnitOfWork) -> Show:
    return await uow.repository(Show).add(Show(name=f"Show {new_uuid7().hex}"))


async def _person(uow: UnitOfWork, show_id: UUID, name: str) -> Person:
    return await uow.repository(Person).add(Person(show_id=show_id, name=name))


async def _episode(
    uow: UnitOfWork, tmp_path: Path, *, workspace: bool = True
) -> tuple[Show, Episode, Path, Path, FakeObjectStore]:
    """A show, one episode and its workspace (``datasets`` and ``root``)."""

    show = await _show(uow)
    datasets = tmp_path / "datasets"
    relative = f"shows/{new_uuid7().hex}/ep"
    episode = await uow.repository(Episode).add(
        Episode(
            show_id=show.id,
            title="Episode",
            workspace=relative if workspace else "",
        )
    )
    root = datasets / relative
    if workspace:
        (root / "analysis").mkdir(parents=True, exist_ok=True)
    store = FakeObjectStore()
    if workspace:
        store.objects[f"datasets/{relative}/episode.toml"] = b'kind = "bundle"\n'
    return show, episode, datasets, root, store


async def _turn(
    uow: UnitOfWork,
    episode_id: UUID,
    cluster: str,
    *,
    start_s: float = 0.0,
    end_s: float = 2.0,
    face_track_id: UUID | None = None,
) -> SpeakerTurn:
    return await uow.repo(SpeakerTurnRepository).add(
        SpeakerTurn(
            episode_id=episode_id,
            cluster=cluster,
            start_s=start_s,
            end_s=end_s,
            face_track_id=face_track_id,
        )
    )


async def _source(uow: UnitOfWork, episode_id: UUID) -> UUID:
    from app.models.source import Source

    source = await uow.repo(SourceRepository).add(
        Source(episode_id=episode_id, kind="angle", key="wide", path="angles/wide.mp4")
    )
    return source.id


async def _track(
    uow: UnitOfWork,
    episode_id: UUID,
    source_id: UUID,
    *,
    start_s: float = 0.5,
    end_s: float = 1.5,
    cluster: str = "wide:c1",
    quality: float = 0.8,
    embedding: list[float] | None = None,
    embedding_model: str | None = FACE_MODEL,
    embedding_dim: int | None = None,
) -> FaceTrack:
    return await uow.repo(FaceTrackRepository).add(
        FaceTrack(
            episode_id=episode_id,
            source_id=source_id,
            start_s=start_s,
            end_s=end_s,
            cx=0.4,
            cy=0.3,
            w=0.2,
            h=0.2,
            cluster=cluster,
            quality=quality,
            embedding=embedding,
            embedding_model=embedding_model,
            embedding_dim=embedding_dim,
        )
    )


def _voice_vector(*values: float) -> list[float]:
    return list(values) + [0.0] * (192 - len(values))


def _face_vector(*values: float) -> list[float]:
    return list(values) + [0.0] * (512 - len(values))


def _entry(
    cluster: str,
    vector: list[float],
    *,
    model: str = MODEL,
    dim: int = 192,
    quality: float = 0.9,
) -> dict[str, Any]:
    return {
        "cluster": cluster,
        "model": model,
        "dim": dim,
        "quality": quality,
        "vector": vector,
    }


def _write_voiceprints(
    store: FakeObjectStore, root: Path, entries: list[dict[str, Any]]
) -> None:
    parts = root.parts
    index = len(parts) - 1 - parts[::-1].index("datasets")
    workspace = "/".join(parts[index + 1 :])
    store.objects[f"datasets/{workspace}/analysis/voiceprints.json"] = json.dumps(
        entries
    ).encode("utf-8")


async def _voiceprint(
    uow: UnitOfWork,
    person_id: UUID,
    vector: list[float],
    *,
    model: str = MODEL,
) -> Voiceprint:
    return await uow.repo(VoiceprintRepository).add(
        Voiceprint(person_id=person_id, model=model, embedding=vector, quality=0.9)
    )


async def _faceprint(
    uow: UnitOfWork,
    person_id: UUID,
    vector: list[float],
    *,
    model: str = FACE_MODEL,
) -> Faceprint:
    return await uow.repo(FaceprintRepository).add(
        Faceprint(person_id=person_id, model=model, embedding=vector, quality=0.9)
    )


async def _suggest(
    uow: UnitOfWork, episode_id: UUID, store: FakeObjectStore
) -> IdentitySuggestions:
    return await IdentityService(uow, store=store).suggest(episode_id)


def _cosine_vector(cosine: float) -> list[float]:
    return _voice_vector(cosine, math.sqrt(1.0 - cosine * cosine))


# --------------------------------------------------------------------------- voice


async def test_voice_candidates_rank_show_prints_by_cosine(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    show, episode, datasets, root, store = await _episode(uow, tmp_path)
    await _turn(uow, episode.id, "S0")
    dana = await _person(uow, show.id, "Dana")
    noa = await _person(uow, show.id, "Noa")
    await _voiceprint(uow, dana.id, _voice_vector(1.0, 0.0))
    await _voiceprint(uow, noa.id, _voice_vector(0.6, 0.8))
    _write_voiceprints(store, root, [_entry("S0", _voice_vector(1.0, 0.0), quality=0.75)])

    result = await _suggest(uow, episode.id, store)

    assert result.match_floor == pytest.approx(0.65)
    assert result.match_margin == pytest.approx(0.06)
    assert result.threshold_source.startswith("settings")
    # No face settings and no calibrated face model: the temporary legacy
    # fallback pair, with its own source string.
    assert result.face_match_floor == pytest.approx(0.65)
    assert result.face_match_margin == pytest.approx(0.06)
    assert result.face_threshold_source == (
        "settings (no calibrated face model thresholds on record)"
    )
    assert result.skipped == ["no faceprints"]
    assert [cluster.cluster for cluster in result.clusters] == ["S0"]
    cluster = result.clusters[0]
    assert cluster.voice_quality == pytest.approx(0.75)
    assert [candidate.person_name for candidate in cluster.voice_candidates] == [
        "Dana",
        "Noa",
    ]
    best = cluster.voice_candidates[0]
    assert best.person_id == dana.id
    assert best.score == pytest.approx(1.0)
    assert best.margin == pytest.approx(0.4)
    assert best.accepted is True
    assert best.evidence == "voice"
    assert cluster.voice_candidates[1].accepted is False
    assert cluster.face_suggestions == []


async def test_voice_prints_are_scoped_to_the_show(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    show, episode, datasets, root, store = await _episode(uow, tmp_path)
    other = await _show(uow)
    await _turn(uow, episode.id, "S0")
    ours = await _person(uow, show.id, "Ours")
    stranger = await _person(uow, other.id, "Stranger")
    await _voiceprint(uow, ours.id, _voice_vector(0.6, 0.8))
    await _voiceprint(uow, stranger.id, _voice_vector(1.0, 0.0))
    _write_voiceprints(store, root, [_entry("S0", _voice_vector(1.0, 0.0))])

    result = await _suggest(uow, episode.id, store)

    names = [c.person_name for c in result.clusters[0].voice_candidates]
    assert names == ["Ours"]
    assert stranger.id not in {
        candidate.person_id for candidate in result.clusters[0].voice_candidates
    }


async def test_voice_prints_are_scoped_to_the_model(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    show, episode, datasets, root, store = await _episode(uow, tmp_path)
    await _turn(uow, episode.id, "S0")
    other = await _person(uow, show.id, "Other model")
    ours = await _person(uow, show.id, "Ours")
    await _voiceprint(uow, other.id, _voice_vector(1.0, 0.0), model="other-model")
    await _voiceprint(uow, ours.id, _voice_vector(0.2, 1.0))
    _write_voiceprints(store, root, [_entry("S0", _voice_vector(1.0, 0.0))])

    result = await _suggest(uow, episode.id, store)

    names = [c.person_name for c in result.clusters[0].voice_candidates]
    assert names == ["Ours"]


async def test_per_person_centroid_is_renormalised(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    show, episode, datasets, root, store = await _episode(uow, tmp_path)
    await _turn(uow, episode.id, "S0")
    dana = await _person(uow, show.id, "Dana")
    noa = await _person(uow, show.id, "Noa")
    # Dana's centroid is mean([1,0], [0.8,0.6]) re-normalised: ~[0.949,0.316].
    await _voiceprint(uow, dana.id, _voice_vector(1.0, 0.0))
    await _voiceprint(uow, dana.id, _voice_vector(0.8, 0.6))
    await _voiceprint(uow, noa.id, _voice_vector(0.6, 0.8))
    _write_voiceprints(store, root, [_entry("S0", _voice_vector(1.0, 0.0))])

    result = await _suggest(uow, episode.id, store)

    dana_candidate, noa_candidate = result.clusters[0].voice_candidates
    expected = 0.9 / math.sqrt(0.9)
    assert dana_candidate.person_name == "Dana"
    assert dana_candidate.score == pytest.approx(expected)
    # Not the raw mean (0.9) and not the best single print (1.0).
    assert dana_candidate.score != pytest.approx(0.9)
    assert dana_candidate.score != pytest.approx(1.0)
    assert dana_candidate.margin == pytest.approx(expected - 0.6)
    assert dana_candidate.margin != 0.0
    assert noa_candidate.score == pytest.approx(0.6)


async def test_similarity_is_compared_to_the_floor_not_distance(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    show, episode, datasets, root, store = await _episode(uow, tmp_path)
    await _turn(uow, episode.id, "S0")
    dana = await _person(uow, show.id, "Dana")
    # Cosine similarity 0.66, i.e. cosine distance 0.34. The distance is below
    # the floor while the similarity is above it: only the similarity counts.
    await _voiceprint(uow, dana.id, _cosine_vector(0.66))
    _write_voiceprints(store, root, [_entry("S0", _voice_vector(1.0, 0.0))])

    result = await _suggest(uow, episode.id, store)

    candidate = result.clusters[0].voice_candidates[0]
    assert candidate.score == pytest.approx(0.66)
    assert 1.0 - candidate.score == pytest.approx(0.34)
    assert candidate.margin == pytest.approx(1.0)
    assert candidate.accepted is True


async def test_empty_enrollment_returns_empty_candidates_and_a_reason(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    _show_row, episode, datasets, root, store = await _episode(uow, tmp_path)
    await _turn(uow, episode.id, "S0")
    _write_voiceprints(store, root, [_entry("S0", _voice_vector(1.0, 0.0))])

    result = await _suggest(uow, episode.id, store)

    assert len(result.clusters) == 1
    assert result.clusters[0].voice_candidates == []
    assert "no show voiceprints" in result.skipped


async def test_suggest_never_writes_or_clears_matches(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    show, episode, datasets, root, store = await _episode(uow, tmp_path)
    await _turn(uow, episode.id, "S0")
    dana = await _person(uow, show.id, "Dana")
    await _voiceprint(uow, dana.id, _voice_vector(1.0, 0.0))
    _write_voiceprints(store, root, [_entry("S0", _voice_vector(1.0, 0.0))])
    before = await uow.session.scalar(select(func.count()).select_from(PersonMatch))

    await _suggest(uow, episode.id, store)

    after = await uow.session.scalar(select(func.count()).select_from(PersonMatch))
    assert after == before
    assert (await uow.repo(SpeakerTurnRepository).list_for_episode(episode.id))
    with pytest.raises(ConflictError):
        await MatchService(uow, store=FakeObjectStore()).require_cleared(episode.id)


async def test_stale_cluster_is_skipped(uow: UnitOfWork, tmp_path: Path) -> None:
    _show_row, episode, datasets, root, store = await _episode(uow, tmp_path)
    await _turn(uow, episode.id, "S0")
    _write_voiceprints(
        store,
        root,
        [
            _entry("S0", _voice_vector(1.0, 0.0)),
            _entry("S9", _voice_vector(1.0, 0.0)),
        ],
    )

    result = await _suggest(uow, episode.id, store)

    assert [cluster.cluster for cluster in result.clusters] == ["S0"]
    assert any("stale cluster 'S9'" in reason for reason in result.skipped)


async def test_entry_model_mismatch_is_skipped(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    _show_row, episode, datasets, root, store = await _episode(uow, tmp_path)
    await _turn(uow, episode.id, "S0")
    _write_voiceprints(store, root, [_entry("S0", _voice_vector(1.0, 0.0), model="other")])

    result = await _suggest(uow, episode.id, store)

    assert result.clusters == []
    assert any("voiceprint model 'other'" in reason for reason in result.skipped)


async def test_unusable_entry_vectors_are_skipped(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    _show_row, episode, datasets, root, store = await _episode(uow, tmp_path)
    for cluster in ("S0", "S1", "S2"):
        await _turn(uow, episode.id, cluster)
    _write_voiceprints(
        store,
        root,
        [
            _entry("S0", _voice_vector(1.0, 0.0), dim=128),
            _entry("S1", _voice_vector()),
            _entry("S2", [1.0] + [0.0] * 190),
        ],
    )

    result = await _suggest(uow, episode.id, store)

    assert result.clusters == []
    reasons = "\n".join(result.skipped)
    assert "dimension 128 is not 192" in reasons
    assert reasons.count("no usable vector") == 2


async def test_missing_voiceprints_file_is_a_skip(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    _show_row, episode, datasets, _root, store = await _episode(uow, tmp_path)

    result = await _suggest(uow, episode.id, store)

    assert result.clusters == []
    assert "missing voiceprints.json" in result.skipped
    assert "no current turns" in result.skipped


async def test_episode_without_a_workspace_is_a_skip(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    _show_row, episode, datasets, _root, store = await _episode(
        uow, tmp_path, workspace=False
    )
    await _turn(uow, episode.id, "S0")

    result = await _suggest(uow, episode.id, store)

    assert result.clusters == []
    assert "missing voiceprints.json" in result.skipped


async def test_suggestions_use_calibrated_thresholds(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    show, episode, datasets, root, store = await _episode(uow, tmp_path)
    await _turn(uow, episode.id, "S0")
    dana = await _person(uow, show.id, "Dana")
    noa = await _person(uow, show.id, "Noa")
    await _voiceprint(uow, dana.id, _voice_vector(1.0, 0.0))
    await _voiceprint(uow, noa.id, _voice_vector(0.9, math.sqrt(0.19)))
    _write_voiceprints(store, root, [_entry("S0", _voice_vector(1.0, 0.0))])
    await uow.repository(Model).add(
        Model(
            kind="voice",
            name="calibrated",
            version="v3",
            path="",
            metrics={"thresholds": {"match_floor": 0.95, "match_margin": 0.5}},
        )
    )

    result = await _suggest(uow, episode.id, store)

    assert result.match_floor == pytest.approx(0.95)
    assert result.match_margin == pytest.approx(0.5)
    assert "calibrated" in result.threshold_source
    # The calibrated voice pair must not leak into the face gates.
    assert result.face_match_floor == pytest.approx(0.65)
    assert result.face_match_margin == pytest.approx(0.06)
    assert "voice" not in result.face_threshold_source
    best = result.clusters[0].voice_candidates[0]
    assert best.score == pytest.approx(1.0)
    assert best.margin == pytest.approx(0.1)
    assert best.accepted is False


# --------------------------------------------------------------------------- face


async def _face_episode(
    uow: UnitOfWork, tmp_path: Path
) -> tuple[Show, Episode, Path, Path, UUID, FakeObjectStore]:
    show, episode, datasets, root, store = await _episode(uow, tmp_path)
    await _turn(uow, episode.id, "S0", start_s=0.0, end_s=2.0)
    source_id = await _source(uow, episode.id)
    _write_voiceprints(store, root, [_entry("S0", _voice_vector(1.0, 0.0))])
    return show, episode, datasets, root, source_id, store


async def _single_person_score_episode(
    uow: UnitOfWork, tmp_path: Path, cosine: float
) -> tuple[Episode, FakeObjectStore]:
    """One enrolled person matching both the voice query and a face track.

    The voice query and the track embedding are both ``[1, 0, ...]``, so the
    voice and face scores are both exactly ``cosine`` (single person, margin
    ``1.0``) and only the floors can differ in the verdict.
    """

    show, episode, _datasets, _root, source_id, store = await _face_episode(
        uow, tmp_path
    )
    dana = await _person(uow, show.id, "Dana")
    other = math.sqrt(1.0 - cosine * cosine)
    await _voiceprint(uow, dana.id, _voice_vector(cosine, other))
    await _faceprint(uow, dana.id, _face_vector(cosine, other))
    await _track(uow, episode.id, source_id, embedding=_face_vector(1.0, 0.0))
    return episode, store


async def test_face_floor_gates_face_candidates_but_not_voice(
    uow: UnitOfWork, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "face_match_floor", 0.9)
    monkeypatch.setattr(settings, "face_match_margin", 0.06)
    episode, store = await _single_person_score_episode(uow, tmp_path, 0.8)

    result = await _suggest(uow, episode.id, store)

    assert result.match_floor == pytest.approx(0.65)
    assert result.face_match_floor == pytest.approx(0.9)
    assert result.face_match_margin == pytest.approx(0.06)
    assert result.face_threshold_source == (
        "settings (face_match_floor/face_match_margin; "
        "no calibrated face model thresholds on record)"
    )
    cluster = result.clusters[0]
    voice = cluster.voice_candidates[0]
    assert voice.score == pytest.approx(0.8)
    assert voice.accepted is True
    face = cluster.face_suggestions[0].candidates[0]
    assert face.score == pytest.approx(0.8)
    assert face.evidence == "face"
    assert face.accepted is False


async def test_voice_floor_gates_voice_candidates_but_not_face(
    uow: UnitOfWork, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "match_floor", 0.9)
    monkeypatch.setattr(settings, "face_match_floor", 0.5)
    monkeypatch.setattr(settings, "face_match_margin", 0.06)
    episode, store = await _single_person_score_episode(uow, tmp_path, 0.8)

    result = await _suggest(uow, episode.id, store)

    assert result.match_floor == pytest.approx(0.9)
    assert result.face_match_floor == pytest.approx(0.5)
    cluster = result.clusters[0]
    voice = cluster.voice_candidates[0]
    assert voice.score == pytest.approx(0.8)
    assert voice.accepted is False
    face = cluster.face_suggestions[0].candidates[0]
    assert face.score == pytest.approx(0.8)
    assert face.accepted is True


async def test_face_margin_gates_face_candidates_but_not_voice(
    uow: UnitOfWork, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Same top-1 score and same top-1/top-2 margin (0.1) for both modalities;
    # only the face margin gate (0.5, not the voice 0.06) rejects the face.
    monkeypatch.setattr(settings, "face_match_floor", 0.65)
    monkeypatch.setattr(settings, "face_match_margin", 0.5)
    show, episode, _datasets, _root, source_id, store = await _face_episode(
        uow, tmp_path
    )
    dana = await _person(uow, show.id, "Dana")
    noa = await _person(uow, show.id, "Noa")
    rival = math.sqrt(0.19)
    await _voiceprint(uow, dana.id, _voice_vector(1.0, 0.0))
    await _voiceprint(uow, noa.id, _voice_vector(0.9, rival))
    await _faceprint(uow, dana.id, _face_vector(1.0, 0.0))
    await _faceprint(uow, noa.id, _face_vector(0.9, rival))
    await _track(uow, episode.id, source_id, embedding=_face_vector(1.0, 0.0))

    result = await _suggest(uow, episode.id, store)

    assert result.match_margin == pytest.approx(0.06)
    assert result.face_match_margin == pytest.approx(0.5)
    cluster = result.clusters[0]
    voice = cluster.voice_candidates[0]
    assert voice.score == pytest.approx(1.0)
    assert voice.margin == pytest.approx(0.1)
    assert voice.accepted is True
    face = cluster.face_suggestions[0].candidates[0]
    assert face.score == pytest.approx(1.0)
    assert face.margin == pytest.approx(0.1)
    assert face.accepted is False


async def test_face_suggestions_rank_show_faceprints(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    show, episode, datasets, _root, source_id, store = await _face_episode(uow, tmp_path)
    dana = await _person(uow, show.id, "Dana")
    noa = await _person(uow, show.id, "Noa")
    await _voiceprint(uow, dana.id, _voice_vector(1.0, 0.0))
    await _faceprint(uow, dana.id, _face_vector(1.0, 0.0))
    await _faceprint(uow, noa.id, _face_vector(0.5, math.sqrt(0.75)))
    track = await _track(
        uow,
        episode.id,
        source_id,
        start_s=0.5,
        end_s=1.5,
        cluster="wide:c7",
        quality=0.7,
        embedding=_face_vector(1.0, 0.0),
    )
    # A track outside every turn is not on screen while this cluster speaks.
    await _track(
        uow,
        episode.id,
        source_id,
        start_s=10.0,
        end_s=11.0,
        embedding=_face_vector(1.0, 0.0),
    )

    result = await _suggest(uow, episode.id, store)

    suggestions = result.clusters[0].face_suggestions
    assert len(suggestions) == 1
    suggestion = suggestions[0]
    assert suggestion.face_track_id == track.id
    assert suggestion.cluster == "wide:c7"
    assert suggestion.start_s == pytest.approx(0.5)
    assert suggestion.end_s == pytest.approx(1.5)
    assert suggestion.quality == pytest.approx(0.7)
    assert [c.person_name for c in suggestion.candidates] == ["Dana", "Noa"]
    assert suggestion.candidates[0].accepted is True
    assert suggestion.candidates[0].evidence == "face"


async def test_face_prints_are_scoped_to_the_show_and_model(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    show, episode, datasets, _root, source_id, store = await _face_episode(uow, tmp_path)
    other = await _show(uow)
    ours = await _person(uow, show.id, "Ours")
    stranger = await _person(uow, other.id, "Stranger")
    other_model = await _person(uow, show.id, "Other model")
    await _voiceprint(uow, ours.id, _voice_vector(1.0, 0.0))
    await _faceprint(uow, ours.id, _face_vector(0.6, 0.8))
    await _faceprint(uow, stranger.id, _face_vector(1.0, 0.0))
    await _faceprint(uow, other_model.id, _face_vector(1.0, 0.0), model="arcface")
    await _track(uow, episode.id, source_id, embedding=_face_vector(1.0, 0.0))

    result = await _suggest(uow, episode.id, store)

    names = [
        candidate.person_name
        for suggestion in result.clusters[0].face_suggestions
        for candidate in suggestion.candidates
    ]
    assert names == ["Ours"]


async def test_face_identity_disabled_is_skipped(
    uow: UnitOfWork, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _show_row, episode, datasets, _root, source_id, store = await _face_episode(
        uow, tmp_path
    )
    monkeypatch.setattr(settings, "face_embed_backend", None)
    await _track(uow, episode.id, source_id, embedding=_face_vector(1.0, 0.0))

    result = await _suggest(uow, episode.id, store)

    assert "face identity not configured" in result.skipped
    assert result.clusters[0].face_suggestions == []


async def test_track_without_embedding_is_skipped(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    show, episode, datasets, _root, source_id, store = await _face_episode(uow, tmp_path)
    dana = await _person(uow, show.id, "Dana")
    await _voiceprint(uow, dana.id, _voice_vector(1.0, 0.0))
    await _faceprint(uow, dana.id, _face_vector(1.0, 0.0))
    await _track(uow, episode.id, source_id, embedding=None)

    result = await _suggest(uow, episode.id, store)

    assert result.clusters[0].face_suggestions == []
    assert "track without embedding" in result.skipped


async def test_track_from_another_face_model_is_skipped(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    show, episode, datasets, _root, source_id, store = await _face_episode(uow, tmp_path)
    dana = await _person(uow, show.id, "Dana")
    await _voiceprint(uow, dana.id, _voice_vector(1.0, 0.0))
    await _faceprint(uow, dana.id, _face_vector(1.0, 0.0))
    # Provenance says another backend produced this embedding; its vector is
    # not comparable to faceprints enrolled under the configured model.
    await _track(
        uow,
        episode.id,
        source_id,
        embedding=_face_vector(1.0, 0.0),
        embedding_model="arcface",
    )

    result = await _suggest(uow, episode.id, store)

    assert result.clusters[0].face_suggestions == []
    assert SKIP_TRACK_MODEL_MISMATCH in result.skipped
    assert "track without embedding" not in result.skipped


async def test_legacy_track_without_provenance_is_skipped_for_other_backends(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    show, episode, datasets, _root, source_id, store = await _face_episode(uow, tmp_path)
    dana = await _person(uow, show.id, "Dana")
    await _voiceprint(uow, dana.id, _voice_vector(1.0, 0.0))
    await _faceprint(uow, dana.id, _face_vector(1.0, 0.0))
    # NULL provenance is a legacy (pre-provenance) embedding: accepted only
    # for the historical default backend, not the configured test model.
    await _track(
        uow,
        episode.id,
        source_id,
        embedding=_face_vector(1.0, 0.0),
        embedding_model=None,
    )

    result = await _suggest(uow, episode.id, store)

    assert result.clusters[0].face_suggestions == []
    assert SKIP_TRACK_MODEL_MISMATCH in result.skipped


async def test_legacy_track_without_provenance_is_accepted_for_sface(
    uow: UnitOfWork, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    show, episode, datasets, _root, source_id, store = await _face_episode(uow, tmp_path)
    monkeypatch.setattr(settings, "face_embed_backend", "sface")
    dana = await _person(uow, show.id, "Dana")
    await _voiceprint(uow, dana.id, _voice_vector(1.0, 0.0))
    await _faceprint(uow, dana.id, _face_vector(1.0, 0.0), model="sface")
    track = await _track(
        uow,
        episode.id,
        source_id,
        embedding=_face_vector(1.0, 0.0),
        embedding_model=None,
    )

    result = await _suggest(uow, episode.id, store)

    suggestions = result.clusters[0].face_suggestions
    assert [suggestion.face_track_id for suggestion in suggestions] == [track.id]
    assert suggestions[0].candidates[0].accepted is True
    assert SKIP_TRACK_MODEL_MISMATCH not in result.skipped


async def test_track_with_matching_model_but_wrong_raw_dim_is_skipped(
    uow: UnitOfWork, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    show, episode, datasets, _root, source_id, store = await _face_episode(uow, tmp_path)
    monkeypatch.setattr(settings, "face_embed_backend", "sface")
    dana = await _person(uow, show.id, "Dana")
    await _voiceprint(uow, dana.id, _voice_vector(1.0, 0.0))
    await _faceprint(uow, dana.id, _face_vector(1.0, 0.0), model="sface")
    # Same backend name but a 512 raw width: a swapped artifact must not mix
    # semantics with the 128-d SFace faceprints.
    await _track(
        uow,
        episode.id,
        source_id,
        embedding=_face_vector(1.0, 0.0),
        embedding_model="sface",
        embedding_dim=512,
    )

    result = await _suggest(uow, episode.id, store)

    assert result.clusters[0].face_suggestions == []
    assert SKIP_TRACK_MODEL_MISMATCH in result.skipped


async def test_track_with_matching_model_and_raw_dim_is_accepted(
    uow: UnitOfWork, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    show, episode, datasets, _root, source_id, store = await _face_episode(uow, tmp_path)
    monkeypatch.setattr(settings, "face_embed_backend", "sface")
    dana = await _person(uow, show.id, "Dana")
    await _voiceprint(uow, dana.id, _voice_vector(1.0, 0.0))
    await _faceprint(uow, dana.id, _face_vector(1.0, 0.0), model="sface")
    track = await _track(
        uow,
        episode.id,
        source_id,
        embedding=_face_vector(1.0, 0.0),
        embedding_model="sface",
        embedding_dim=128,
    )

    result = await _suggest(uow, episode.id, store)

    suggestions = result.clusters[0].face_suggestions
    assert [suggestion.face_track_id for suggestion in suggestions] == [track.id]
    assert SKIP_TRACK_MODEL_MISMATCH not in result.skipped


async def test_no_faceprints_is_a_skip(uow: UnitOfWork, tmp_path: Path) -> None:
    _show_row, episode, datasets, _root, source_id, store = await _face_episode(
        uow, tmp_path
    )
    await _track(uow, episode.id, source_id, embedding=_face_vector(1.0, 0.0))

    result = await _suggest(uow, episode.id, store)

    assert "no faceprints" in result.skipped
    assert result.clusters[0].face_suggestions == []


# --------------------------------------------------------------------------- ordering


async def test_candidate_order_is_deterministic(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    show, episode, datasets, root, store = await _episode(uow, tmp_path)
    await _turn(uow, episode.id, "S0")
    zed = await _person(uow, show.id, "Zed")
    amy = await _person(uow, show.id, "Amy")
    await _voiceprint(uow, zed.id, _voice_vector(0.6, 0.8))
    await _voiceprint(uow, amy.id, _voice_vector(0.6, 0.8))
    _write_voiceprints(store, root, [_entry("S0", _voice_vector(1.0, 0.0))])
    service = IdentityService(uow, store=store)

    first = await service.suggest(episode.id)
    second = await service.suggest(episode.id)

    assert first == second
    assert [c.person_name for c in first.clusters[0].voice_candidates] == [
        "Amy",
        "Zed",
    ]


# --------------------------------------------------------------------------- AS-norm / QMF
#
# Hand-computed AS-norm values (population std, ddof=0):
# cohort cosines to the query are listed per test; the adjusted score is
# ``0.5 * ((s - mu_q) / sigma_q + (s - mu_e) / sigma_e)``.


def _vec2(x: float, y: float) -> np.ndarray:
    return np.array([x, y], dtype=np.float64)


def test_as_norm_matches_hand_computed_symmetric_cohort() -> None:
    # Query (1,0) vs cohort {(1,0)x2, (0,1)x2, (0,-1)x2, (-1,0)x2}: cosines
    # [1,1,0,0,0,0,-1,-1], mu_q = 0, sigma_q = sqrt(1/2). Enrollment
    # (0.6,0.8) vs the cohort: [0.6,0.6,0.8,0.8,-0.8,-0.8,-0.6,-0.6], mu_e = 0,
    # sigma_e = sqrt(1/2). Raw score 0.6, so adjusted = 0.6 / sqrt(1/2).
    cohort = (
        [_vec2(1.0, 0.0)] * 2
        + [_vec2(0.0, 1.0)] * 2
        + [_vec2(0.0, -1.0)] * 2
        + [_vec2(-1.0, 0.0)] * 2
    )

    adjusted = _as_norm_score(0.6, _vec2(1.0, 0.0), _vec2(0.6, 0.8), cohort)

    assert adjusted == pytest.approx(0.6 * math.sqrt(2.0))
    assert adjusted != pytest.approx(0.6)


def test_as_norm_matches_hand_computed_asymmetric_cohort() -> None:
    # Cohort {(0.6,0.8)x4, (0.6,-0.8)x2, (-0.6,0.8)x2}, query (1,0),
    # enrollment (0,1), raw score 0. Query cosines: six 0.6, two -0.6, so
    # mu_q = 0.3 and sigma_q = sqrt(0.36 - 0.09) = sqrt(0.27). Enrollment
    # cosines: six 0.8, two -0.8, so mu_e = 0.4 and sigma_e = sqrt(0.48).
    # Adjusted = -0.5 * (0.3/sqrt(0.27) + 0.4/sqrt(0.48)) = -1/sqrt(3).
    cohort = (
        [_vec2(0.6, 0.8)] * 4 + [_vec2(0.6, -0.8)] * 2 + [_vec2(-0.6, 0.8)] * 2
    )

    adjusted = _as_norm_score(0.0, _vec2(1.0, 0.0), _vec2(0.0, 1.0), cohort)

    assert adjusted == pytest.approx(
        -0.5 * (0.3 / math.sqrt(0.27) + 0.4 / math.sqrt(0.48))
    )
    assert adjusted == pytest.approx(-1.0 / math.sqrt(3.0))


def test_as_norm_small_or_flat_cohort_is_a_noop() -> None:
    query = _vec2(1.0, 0.0)
    enrollment = _vec2(0.6, 0.8)

    # Seven vectors: below the minimum cohort size, raw cosine stands.
    small = [_vec2(0.6, 0.8)] * 7
    assert _as_norm_score(0.6, query, enrollment, small) == 0.6
    assert _as_norm_score(0.6, query, enrollment, []) == 0.6
    # Eight identical vectors: zero variance, nothing to normalise by.
    flat = [_vec2(0.6, 0.8)] * 8
    assert _as_norm_score(0.6, query, enrollment, flat) == 0.6


def test_cohort_excluding_drops_only_the_target_person() -> None:
    from app.services.identity import _cohort_excluding

    dana = new_uuid7()
    noa = new_uuid7()
    samples = {
        dana: [_vec2(1.0, 0.0), _vec2(0.0, 1.0)],
        noa: [_vec2(0.6, 0.8)],
    }

    cohort = _cohort_excluding(samples, dana)

    assert len(cohort) == 1
    assert cohort[0] == pytest.approx(_vec2(0.6, 0.8))


def test_rank_applies_asnorm_only_to_voice_evidence() -> None:
    dana = new_uuid7()
    centroids = {dana: ("Dana", _vec2(1.0, 0.0))}
    # Query and enrollment are both (1,0); cohort cosines to both are six
    # 0.6 and two -0.6 (mu 0.3, sigma sqrt(0.27)), raw score 1.0.
    cohorts = {dana: [_vec2(0.6, 0.8)] * 6 + [_vec2(-0.6, 0.8)] * 2}

    voice = _rank(_vec2(1.0, 0.0), centroids, 0.65, 0.06, "voice", cohorts)
    face = _rank(_vec2(1.0, 0.0), centroids, 0.65, 0.06, "face", cohorts)

    assert voice[0].score == pytest.approx((1.0 - 0.3) / math.sqrt(0.27))
    # Face evidence is never adjusted, even if cohorts are handed in.
    assert face[0].score == pytest.approx(1.0)


def test_effective_floor_quality_penalty_is_monotone() -> None:
    # k = 0.2 over floor 0.65: quality 1 -> 0.65, 0.5 -> 0.75, 0 -> 0.85.
    floors = [_effective_floor(0.65, quality, 0.2) for quality in (1.0, 0.5, 0.0)]

    assert floors == pytest.approx([0.65, 0.75, 0.85])
    assert floors[0] < floors[1] < floors[2]
    # Default k = 0 leaves every gate exactly at the resolved floor.
    assert _effective_floor(0.65, 0.0, 0.0) == pytest.approx(0.65)
    # Out-of-range qualities clamp to the same [0, 1] contract as _quality.
    assert _effective_floor(0.65, 1.5, 0.2) == pytest.approx(0.65)
    assert _effective_floor(0.65, -0.5, 0.2) == pytest.approx(0.85)


async def _cohort_episode(
    uow: UnitOfWork, tmp_path: Path, *, quality: float = 0.9
) -> tuple[Episode, FakeObjectStore, Person]:
    """Dana (two e1 samples) plus eight one-sample others on one show.

    Dana's AS-norm cohort is exactly the eight other samples: six with
    first coordinate 0.6 and two with -0.6, so for query and enrollment
    both e1 the cohort cosines have mu 0.3 and sigma sqrt(0.27).
    """

    show, episode, _datasets, root, store = await _episode(uow, tmp_path)
    await _turn(uow, episode.id, "S0")
    dana = await _person(uow, show.id, "Dana")
    await _voiceprint(uow, dana.id, _voice_vector(1.0, 0.0))
    await _voiceprint(uow, dana.id, _voice_vector(1.0, 0.0))
    for index in range(6):
        other = await _person(uow, show.id, f"Other {index}")
        await _voiceprint(uow, other.id, _voice_vector(0.6, 0.8))
    for index in range(6, 8):
        other = await _person(uow, show.id, f"Other {index}")
        await _voiceprint(uow, other.id, _voice_vector(-0.6, 0.8))
    _write_voiceprints(
        store, root, [_entry("S0", _voice_vector(1.0, 0.0), quality=quality)]
    )
    return episode, store, dana


async def test_asnorm_excludes_the_target_person_from_the_cohort(
    uow: UnitOfWork, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "voice_asnorm", True)
    episode, store, dana = await _cohort_episode(uow, tmp_path)

    result = await _suggest(uow, episode.id, store)

    best = result.clusters[0].voice_candidates[0]
    assert best.person_id == dana.id
    # (1 - 0.3) / sqrt(0.27) over the eight *other* samples only. Including
    # Dana's own two e1 samples would give (1 - 0.44) / sqrt(0.2944) instead.
    assert best.score == pytest.approx((1.0 - 0.3) / math.sqrt(0.27))
    assert best.accepted is True


async def test_asnorm_small_cohort_falls_back_to_raw_cosines_in_suggest(
    uow: UnitOfWork, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "voice_asnorm", True)
    show, episode, _datasets, root, store = await _episode(uow, tmp_path)
    await _turn(uow, episode.id, "S0")
    dana = await _person(uow, show.id, "Dana")
    noa = await _person(uow, show.id, "Noa")
    await _voiceprint(uow, dana.id, _voice_vector(1.0, 0.0))
    await _voiceprint(uow, noa.id, _voice_vector(0.6, 0.8))
    _write_voiceprints(store, root, [_entry("S0", _voice_vector(1.0, 0.0))])

    result = await _suggest(uow, episode.id, store)

    candidates = result.clusters[0].voice_candidates
    assert [candidate.person_name for candidate in candidates] == ["Dana", "Noa"]
    # Each candidate's cohort is the single other sample (< 8): raw cosines.
    assert candidates[0].score == pytest.approx(1.0)
    assert candidates[1].score == pytest.approx(0.6)
    assert candidates[0].accepted is True


async def test_asnorm_and_qmf_default_off_is_identical_to_raw_cosine(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    # The fixture pins voice_asnorm=False / voice_qmf_k=0.0. Even with a
    # full cohort enrolled and a zero-quality query, scores and gates are
    # today's raw cosines and floor.
    episode, store, dana = await _cohort_episode(uow, tmp_path, quality=0.0)

    result = await _suggest(uow, episode.id, store)

    candidates = result.clusters[0].voice_candidates
    assert candidates[0].person_id == dana.id
    assert candidates[0].score == pytest.approx(1.0)
    assert candidates[0].margin == pytest.approx(0.4)
    assert candidates[0].accepted is True
    assert sorted(candidate.score for candidate in candidates[1:]) == pytest.approx(
        [-0.6, -0.6] + [0.6] * 6
    )


async def test_asnorm_leaves_face_evidence_unchanged_in_suggest(
    uow: UnitOfWork, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "voice_asnorm", True)
    episode, store, dana = await _cohort_episode(uow, tmp_path)
    source_id = await _source(uow, episode.id)
    await _faceprint(uow, dana.id, _face_vector(1.0, 0.0))
    await _track(uow, episode.id, source_id, embedding=_face_vector(1.0, 0.0))

    result = await _suggest(uow, episode.id, store)

    cluster = result.clusters[0]
    assert cluster.voice_candidates[0].person_id == dana.id
    assert cluster.voice_candidates[0].score == pytest.approx(
        (1.0 - 0.3) / math.sqrt(0.27)
    )
    face = cluster.face_suggestions[0].candidates[0]
    assert face.person_id == dana.id
    assert face.score == pytest.approx(1.0)
    assert face.accepted is True


async def test_qmf_raises_the_voice_gate_for_low_quality_queries(
    uow: UnitOfWork, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "voice_qmf_k", 0.2)
    show, episode, _datasets, root, store = await _episode(uow, tmp_path)
    await _turn(uow, episode.id, "S0")
    source_id = await _source(uow, episode.id)
    dana = await _person(uow, show.id, "Dana")
    await _voiceprint(uow, dana.id, _cosine_vector(0.8))
    await _faceprint(uow, dana.id, _face_vector(0.8, 0.6))
    await _track(uow, episode.id, source_id, embedding=_face_vector(1.0, 0.0))
    _write_voiceprints(
        store, root, [_entry("S0", _voice_vector(1.0, 0.0), quality=0.0)]
    )

    result = await _suggest(uow, episode.id, store)

    cluster = result.clusters[0]
    voice = cluster.voice_candidates[0]
    # Effective floor 0.65 + 0.2 * (1 - 0) = 0.85 rejects the raw 0.8 score;
    # the face gate is untouched and the same 0.8 face score still passes.
    assert voice.score == pytest.approx(0.8)
    assert voice.accepted is False
    face = cluster.face_suggestions[0].candidates[0]
    assert face.score == pytest.approx(0.8)
    assert face.accepted is True

    # The same episode with a perfect-quality query clears the plain floor.
    _write_voiceprints(
        store, root, [_entry("S0", _voice_vector(1.0, 0.0), quality=1.0)]
    )
    result = await _suggest(uow, episode.id, store)
    assert result.clusters[0].voice_candidates[0].accepted is True


# --------------------------------------------------------------------------- thresholds


async def test_threshold_resolver_prefers_model_metrics(
    uow: UnitOfWork,
) -> None:
    fallback = await resolve_match_thresholds(uow, None)
    assert fallback == (
        0.65,
        0.06,
        "settings (no calibrated voice model thresholds on record)",
    )
    model = await uow.repository(Model).add(
        Model(
            kind="voice",
            name="calibrated",
            version="v2",
            path="",
            metrics={"thresholds": {"match_floor": 0.91, "match_margin": 0.07}},
        )
    )

    measured = await resolve_match_thresholds(uow, None)
    explicit = await resolve_match_thresholds(uow, model.id)

    assert measured == explicit
    assert measured[:2] == (pytest.approx(0.91), pytest.approx(0.07))
    assert "calibrated" in measured[2] and "v2" in measured[2]


async def test_threshold_resolver_falls_back_on_partial_metrics(
    uow: UnitOfWork,
) -> None:
    await uow.repository(Model).add(
        Model(
            kind="voice",
            name="partial",
            version="v1",
            path="",
            metrics={"thresholds": {"match_floor": 0.9}},
        )
    )

    floor, margin, source = await resolve_match_thresholds(uow, None)

    assert (floor, margin) == (pytest.approx(0.65), pytest.approx(0.06))
    assert source.startswith("settings")


async def test_threshold_resolver_rejects_a_non_voice_model(
    uow: UnitOfWork,
) -> None:
    asd = await uow.repository(Model).add(
        Model(kind="asd", name="asd", version="v1", path="")
    )

    with pytest.raises(InvalidOperationError, match="not a voice model"):
        await resolve_match_thresholds(uow, asd.id)


async def test_face_threshold_resolver_precedence(
    uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Legacy fallback: no face model on record, no face settings.
    fallback = await resolve_face_thresholds(uow, None)
    assert fallback == (
        0.65,
        0.06,
        "settings (no calibrated face model thresholds on record)",
    )
    # Face settings win over the legacy pair.
    monkeypatch.setattr(settings, "face_match_floor", 0.81)
    monkeypatch.setattr(settings, "face_match_margin", 0.21)
    configured = await resolve_face_thresholds(uow, None)
    assert configured == (
        0.81,
        0.21,
        "settings (face_match_floor/face_match_margin; "
        "no calibrated face model thresholds on record)",
    )
    # A calibrated face model wins over the face settings as a pair.
    model = await uow.repository(Model).add(
        Model(
            kind="face",
            name="calibrated-face",
            version="v2",
            path="",
            metrics={"thresholds": {"match_floor": 0.91, "match_margin": 0.07}},
        )
    )

    measured = await resolve_face_thresholds(uow, None)
    explicit = await resolve_face_thresholds(uow, model.id)

    assert measured == explicit
    assert measured[:2] == (pytest.approx(0.91), pytest.approx(0.07))
    assert "calibrated-face" in measured[2] and "v2" in measured[2]
    assert measured[2].endswith('(metrics["thresholds"])')


async def test_face_threshold_resolver_falls_back_on_partial_metrics(
    uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "face_match_floor", 0.81)
    monkeypatch.setattr(settings, "face_match_margin", 0.21)
    partial = await uow.repository(Model).add(
        Model(
            kind="face",
            name="partial-face",
            version="v1",
            path="",
            metrics={"thresholds": {"match_floor": 0.99}},
        )
    )
    boolean = await uow.repository(Model).add(
        Model(
            kind="face",
            name="boolean-face",
            version="v1",
            path="",
            metrics={"thresholds": {"match_floor": 0.99, "match_margin": True}},
        )
    )

    # A partial (or boolean) model object never mixes with the settings
    # layer: the whole settings pair applies.
    for model_id in (None, partial.id, boolean.id):
        floor, margin, source = await resolve_face_thresholds(uow, model_id)
        assert (floor, margin) == (pytest.approx(0.81), pytest.approx(0.21))
        assert "face_match_floor/face_match_margin" in source


async def test_face_threshold_resolver_inherits_legacy_per_setting(
    uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "face_match_floor", 0.81)
    floor, margin, source = await resolve_face_thresholds(uow, None)
    assert (floor, margin) == (pytest.approx(0.81), pytest.approx(0.06))
    assert "face_match_floor + legacy match_margin" in source

    monkeypatch.setattr(settings, "face_match_floor", None)
    monkeypatch.setattr(settings, "face_match_margin", 0.21)
    floor, margin, source = await resolve_face_thresholds(uow, None)
    assert (floor, margin) == (pytest.approx(0.65), pytest.approx(0.21))
    assert "legacy match_floor + face_match_margin" in source


async def test_face_threshold_resolver_rejects_a_non_face_model(
    uow: UnitOfWork,
) -> None:
    voice = await uow.repository(Model).add(
        Model(kind="voice", name="voice", version="v1", path="")
    )

    with pytest.raises(InvalidOperationError, match="not a face model"):
        await resolve_face_thresholds(uow, voice.id)


async def test_pensieve_thresholds_ignore_face_thresholds(
    uow: UnitOfWork, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Pensieve keeps the voice gates even when face gates are configured
    # and a calibrated face model is on record.
    monkeypatch.setattr(settings, "face_match_floor", 0.81)
    monkeypatch.setattr(settings, "face_match_margin", 0.21)
    await uow.repository(Model).add(
        Model(
            kind="face",
            name="calibrated-face",
            version="v2",
            path="",
            metrics={"thresholds": {"match_floor": 0.91, "match_margin": 0.07}},
        )
    )
    service = PensieveExportService(
        uow, exports_dir=tmp_path / "exports", exports_store=FakeObjectStore()
    )

    assert await service._thresholds(None) == await resolve_match_thresholds(
        uow, None
    )
    assert (await service._thresholds(None))[:2] == (0.65, 0.06)


async def test_pensieve_thresholds_delegate_to_the_shared_resolver(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    service = PensieveExportService(uow, exports_dir=tmp_path / "exports", exports_store=FakeObjectStore())
    assert await service._thresholds(None) == await resolve_match_thresholds(
        uow, None
    )
    await uow.repository(Model).add(
        Model(
            kind="voice",
            name="calibrated",
            version="v2",
            path="",
            metrics={"thresholds": {"match_floor": 0.88, "match_margin": 0.05}},
        )
    )
    assert await service._thresholds(None) == await resolve_match_thresholds(
        uow, None
    )
    assert (await service._thresholds(None))[:2] == (0.88, 0.05)


# --------------------------------------------------------------------------- repositories


async def test_print_repositories_list_show_rows(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    show, _episode_row, _datasets, _root, _store = await _episode(uow, tmp_path)
    other = await _show(uow)
    dana = await _person(uow, show.id, "Dana")
    noa = await _person(uow, show.id, "Noa")
    stranger = await _person(uow, other.id, "Stranger")
    await _voiceprint(uow, dana.id, _voice_vector(1.0, 0.0))
    await _voiceprint(uow, dana.id, _voice_vector(0.8, 0.6))
    await _voiceprint(uow, noa.id, _voice_vector(0.0, 1.0))
    await _voiceprint(uow, stranger.id, _voice_vector(1.0, 0.0))
    await _voiceprint(uow, noa.id, _voice_vector(1.0, 0.0), model="other")
    await _faceprint(uow, dana.id, _face_vector(1.0, 0.0))
    await _faceprint(uow, stranger.id, _face_vector(1.0, 0.0))

    voice_rows = await uow.repo(VoiceprintRepository).list_for_show(
        show.id, MODEL
    )
    face_rows = await uow.repo(FaceprintRepository).list_for_show(
        show.id, FACE_MODEL
    )

    assert [name for _id, name, _embedding in voice_rows] == [
        "Dana",
        "Dana",
        "Noa",
    ]
    assert {person_id for person_id, _name, _embedding in voice_rows} == {
        dana.id,
        noa.id,
    }
    assert [(person_id, name) for person_id, name, _e in face_rows] == [
        (dana.id, "Dana")
    ]


# --------------------------------------------------------------------------- API


@pytest.fixture
async def client(uow: UnitOfWork) -> AsyncIterator[AsyncClient]:
    async def override_uow() -> AsyncIterator[UnitOfWork]:
        yield uow

    app.dependency_overrides[get_uow] = override_uow
    transport = ASGITransport(app=app)
    try:
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            yield client
    finally:
        app.dependency_overrides.clear()


async def test_suggestions_endpoint_returns_200_and_404(
    client: AsyncClient, uow: UnitOfWork, tmp_path: Path
) -> None:
    show, episode, datasets, root, store = await _episode(uow, tmp_path)
    await _turn(uow, episode.id, "S0")
    dana = await _person(uow, show.id, "Dana")
    await _voiceprint(uow, dana.id, _voice_vector(1.0, 0.0))
    _write_voiceprints(store, root, [_entry("S0", _voice_vector(1.0, 0.0))])
    app.dependency_overrides[get_identity_service] = lambda: IdentityService(
        uow, store=store
    )

    response = await client.get(
        f"/api/episodes/{episode.id}/matches/suggestions"
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["episode_id"] == str(episode.id)
    assert body["match_floor"] == pytest.approx(0.65)
    assert body["threshold_source"].startswith("settings")
    assert body["face_match_floor"] == pytest.approx(0.65)
    assert body["face_match_margin"] == pytest.approx(0.06)
    assert body["face_threshold_source"] == (
        "settings (no calibrated face model thresholds on record)"
    )
    assert [cluster["cluster"] for cluster in body["clusters"]] == ["S0"]
    assert body["clusters"][0]["voice_candidates"][0]["person_id"] == str(dana.id)
    assert body["clusters"][0]["voice_candidates"][0]["accepted"] is True
    assert "embedding" not in response.text and "vector" not in response.text

    missing = await client.get(
        f"/api/episodes/{new_uuid7()}/matches/suggestions"
    )

    assert missing.status_code == 404
