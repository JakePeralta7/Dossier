"""Backend import surfaces, registries, filters and startup resolution."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import pytest

from app.checks import (
    embedder_dimension_errors,
    expected_embedding_dimension,
    validate_backends,
)
from app.config import settings
from app.core.protocols import FaceDetection, FaceTrackData, Frame
from app.core.registry import DuplicateRegistration, UnknownRegistration
from app.detect.faces import filter_detections

ROOT = Path(__file__).resolve().parents[1]
HEAVY_MODULES = ("cv2", "sherpa_onnx", "onnxruntime", "torch")
LAZY_IMPORT_MODULES = (
    "app.main",
    "app.detect.faces",
    "app.detect.diarize",
    "app.detect.asd",
    "app.embed.voice",
    "app.embed.face",
    "app.queue.settings",
)


def test_import_surface_does_not_touch_heavy_libraries() -> None:
    """A fresh interpreter blocks the worker libraries at import time."""

    script = f"""
import builtins, importlib, sys
blocked = {HEAVY_MODULES!r}
real_import = builtins.__import__

def guarded(name, *args, **kwargs):
    if name.split(".")[0] in blocked:
        raise AssertionError(f"module-scope import of {{name}}")
    return real_import(name, *args, **kwargs)

builtins.__import__ = guarded
for module in {LAZY_IMPORT_MODULES!r}:
    importlib.import_module(module)
print("ok")
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        env=os.environ.copy(),
    )
    assert completed.returncode == 0, completed.stderr
    assert "ok" in completed.stdout


def test_every_backend_registry_has_its_default_key() -> None:
    from app.detect.registry import ASD_BACKENDS, DIARIZERS, FACE_DETECTORS
    from app.embed.registry import FACE_EMBEDDERS, VOICE_EMBEDDERS

    assert "yunet" in FACE_DETECTORS
    assert "sherpa" in DIARIZERS
    assert "light-asd" in ASD_BACKENDS
    assert "eres2net" in VOICE_EMBEDDERS
    assert "eres2net-onnx" in VOICE_EMBEDDERS
    assert "ecapa-onnx" in VOICE_EMBEDDERS
    assert "arcface" in FACE_EMBEDDERS
    assert "sface" in FACE_EMBEDDERS


def test_duplicate_unknown_and_thawed() -> None:
    from app.detect.registry import FACE_DETECTORS

    class FakeDetector:
        name = "fake"

    with FACE_DETECTORS.thawed():
        with pytest.raises(DuplicateRegistration):
            FACE_DETECTORS.add("yunet", FakeDetector)
        FACE_DETECTORS.add("test-fake", FakeDetector)
        assert FACE_DETECTORS.get("test-fake") is FakeDetector
    with pytest.raises(UnknownRegistration):
        FACE_DETECTORS.get("missing")


def _detection(
    *,
    score: float = 0.9,
    x: float = 100.0,
    y: float = 100.0,
    w: float = 100.0,
    h: float = 100.0,
) -> FaceDetection:
    frame = Frame(image=np.zeros((1000, 1000, 3), dtype=np.uint8), timestamp_s=0.0)
    return FaceDetection(frame=frame, x=x, y=y, w=w, h=h, score=score)


def _kept(**kwargs: float) -> bool:
    return bool(
        filter_detections(
            [_detection(**kwargs)],
            frame_width=1000,
            frame_height=1000,
        )
    )


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"score": 0.8}, True),
        ({"score": 0.7999}, False),
        ({"w": 30.0, "h": 30.0}, True),
        ({"w": 29.9, "h": 29.9}, False),
        ({"y": 630.0, "h": 100.0}, True),  # cy = 680
        ({"y": 631.0, "h": 100.0}, False),  # cy = 681
        ({"w": 55.0, "h": 100.0}, True),  # aspect 0.55
        ({"w": 54.0, "h": 100.0}, False),
        ({"w": 340.0, "h": 100.0}, True),  # aspect 3.4
        ({"w": 341.0, "h": 100.0}, False),
        ({"x": 10.0}, True),
        ({"x": 9.9}, False),
        ({"x": 890.0, "w": 100.0}, True),  # right edge 990
        ({"x": 891.0, "w": 100.0}, False),
    ],
)
def test_filter_thresholds(kwargs: dict[str, float], expected: bool) -> None:
    assert _kept(**kwargs) is expected


def test_filter_rejects_invalid_geometry() -> None:
    with pytest.raises(ValueError):
        filter_detections([], frame_width=0, frame_height=100)
    with pytest.raises(ValueError):
        filter_detections([], frame_width=100, frame_height=100, min_aspect=2.0, max_aspect=1.0)


_LANDMARK_ROW = [
    100.0,
    100.0,
    100.0,
    100.0,
    110.0,
    120.0,
    150.0,
    120.0,
    130.0,
    140.0,
    115.0,
    170.0,
    145.0,
    170.0,
    0.9,
]


def _yunet_with_rows(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, rows: list[list[float]]
):
    from types import SimpleNamespace

    from app.detect.faces import YuNetDetector

    class FakeDetector:
        def setInputSize(self, _size: tuple[int, int]) -> None:
            pass

        def detect(self, _image: np.ndarray):
            return None, np.asarray(rows, dtype=np.float32)

    monkeypatch.setitem(
        sys.modules,
        "cv2",
        SimpleNamespace(
            FaceDetectorYN_create=lambda *_args, **_kwargs: FakeDetector()
        ),
    )
    model = tmp_path / "yunet.onnx"
    model.write_bytes(b"fake model")
    return YuNetDetector(model)


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        (
            _LANDMARK_ROW,
            (
                (110.0, 120.0),
                (150.0, 120.0),
                (130.0, 140.0),
                (115.0, 170.0),
                (145.0, 170.0),
            ),
        ),
        (
            [100.0, 100.0, 100.0, 100.0] + [float("nan")] * 10 + [0.9],
            None,
        ),
        ([100.0, 100.0, 100.0, 100.0, 0.9], None),
    ],
)
def test_yunet_landmarks_are_parsed_or_left_empty(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    row: list[float],
    expected: tuple[tuple[float, float], ...] | None,
) -> None:
    detector = _yunet_with_rows(monkeypatch, tmp_path, [row])
    frame = Frame(image=np.zeros((480, 640, 3), dtype=np.uint8), timestamp_s=0.0)

    [detection] = detector.detect_blocking([frame])

    assert detection.score == pytest.approx(0.9)
    assert detection.landmarks == expected


def test_face_affine_maps_landmarks_onto_the_arcface_template() -> None:
    cv2 = pytest.importorskip("cv2")
    from app.media.crops import ARCFACE_TEMPLATE, _face_affine

    # A pure similarity transform of the template must be recovered exactly.
    source = ARCFACE_TEMPLATE * np.float32(1.75) + np.array(
        [12.0, -20.0], dtype=np.float32
    )
    matrix = _face_affine(source, (112, 112))

    assert matrix.shape == (2, 3)
    mapped = cv2.transform(source.reshape(1, -1, 2), matrix).reshape(-1, 2)
    assert np.allclose(mapped, ARCFACE_TEMPLATE, atol=1.0)


def test_face_affine_rejects_invalid_landmarks() -> None:
    pytest.importorskip("cv2")
    from app.media.crops import _face_affine

    with pytest.raises(ValueError):
        _face_affine([(1.0, 2.0)] * 4)
    with pytest.raises(ValueError):
        _face_affine([(float("nan"), 2.0)] * 5)


def test_embedder_dimensions_match_the_vector_columns() -> None:
    assert expected_embedding_dimension("voice") == 192
    assert expected_embedding_dimension("face") == 512
    assert embedder_dimension_errors("voice", 192) == []
    assert embedder_dimension_errors("face", 512) == []
    assert embedder_dimension_errors("voice", 128)
    assert embedder_dimension_errors("voice", None)
    with pytest.raises(ValueError):
        expected_embedding_dimension("audio")


def test_light_asd_mfcc_shape() -> None:
    from app.detect.asd import mfcc

    time = np.arange(16_000) / 16_000
    features = mfcc(0.5 * np.sin(2 * np.pi * 220 * time).astype(np.float32))

    assert features.shape[1] == 13
    assert 95 <= features.shape[0] <= 101
    assert np.isfinite(features).all()
    assert mfcc(np.zeros(0, dtype=np.float32)).shape == (0, 13)
    with pytest.raises(ValueError):
        mfcc(np.zeros(160, dtype=np.float32), sample_rate=8_000)


def _asd_track(*, start_s: float = 0.0, end_s: float = 1.0) -> FaceTrackData:
    return FaceTrackData(
        source_id=uuid4(),
        start_s=start_s,
        end_s=end_s,
        cx=0.5,
        cy=0.5,
        w=0.2,
        h=0.2,
    )


def test_light_asd_protocol_exposes_frame_scores() -> None:
    from app.core.protocols import ActiveSpeakerDetector
    from app.detect.asd import LightAsdScorer

    assert hasattr(ActiveSpeakerDetector, "frame_scores")
    assert hasattr(LightAsdScorer, "frame_scores")


async def test_light_asd_frame_scores_uses_provider_and_track_interval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.detect.asd import LightAsdScorer

    scorer = object.__new__(LightAsdScorer)
    crops = [np.zeros((112, 112), dtype=np.uint8)]
    scorer.crop_provider = lambda _track: crops
    samples = np.arange(48_000, dtype=np.float32)

    async def fake_decode(_path: Path, *, sample_rate: int) -> np.ndarray:
        assert sample_rate == 16_000
        return samples

    seen: dict[str, Any] = {}

    def fake_blocking(_self, crops_arg, audio_arg, *, fps=25.0):  # type: ignore[no-untyped-def]
        seen["crops"] = list(crops_arg)
        seen["audio"] = audio_arg
        seen["fps"] = fps
        return np.asarray([0.25, 0.75], dtype=np.float32)

    monkeypatch.setattr("app.detect.asd.decode_audio_async", fake_decode)
    monkeypatch.setattr(LightAsdScorer, "frame_scores_blocking", fake_blocking)

    scores = await scorer.frame_scores(
        _asd_track(start_s=1.0, end_s=2.0), tmp_path / "audio.wav"
    )

    assert scores == [0.25, 0.75]
    assert seen["crops"] == crops
    assert seen["fps"] == 25.0
    np.testing.assert_array_equal(seen["audio"], samples[16_000:32_000])


async def test_light_asd_frame_scores_requires_a_crop_provider(
    tmp_path: Path,
) -> None:
    from app.detect.asd import LightAsdScorer

    scorer = object.__new__(LightAsdScorer)
    scorer.crop_provider = None

    with pytest.raises(RuntimeError, match="face crops"):
        await scorer.frame_scores(_asd_track(), tmp_path / "audio.wav")


async def test_light_asd_scores_still_aggregates_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.detect.asd import LightAsdScorer

    scorer = object.__new__(LightAsdScorer)
    scorer.crop_provider = lambda _track: [np.zeros((112, 112), dtype=np.uint8)]

    async def fake_decode(_path: Path, *, sample_rate: int) -> np.ndarray:
        return np.zeros(sample_rate, dtype=np.float32)

    monkeypatch.setattr("app.detect.asd.decode_audio_async", fake_decode)
    monkeypatch.setattr(
        LightAsdScorer,
        "frame_scores_blocking",
        lambda _self, _crops, _audio, *, fps=25.0: np.asarray(
            [0.2, 0.4, 0.9], dtype=np.float32
        ),
    )

    scores = await scorer.scores([_asd_track()], tmp_path / "audio.wav")

    assert scores == [pytest.approx(0.5)]


async def test_light_asd_frame_scores_reuses_crops_and_samples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.detect.asd import LightAsdScorer

    scorer = object.__new__(LightAsdScorer)
    scorer.crop_provider = None
    samples = np.arange(48_000, dtype=np.float32)
    crops = [np.zeros((112, 112), dtype=np.uint8)]
    seen: dict[str, Any] = {}

    async def no_decode(_path: Path, *, sample_rate: int) -> np.ndarray:
        raise AssertionError("precomputed samples must not be decoded again")

    def fake_blocking(_self, crops_arg, audio_arg, *, fps=25.0):  # type: ignore[no-untyped-def]
        seen["crops"] = list(crops_arg)
        seen["audio"] = audio_arg
        return np.asarray([0.5], dtype=np.float32)

    monkeypatch.setattr("app.detect.asd.decode_audio_async", no_decode)
    monkeypatch.setattr(LightAsdScorer, "frame_scores_blocking", fake_blocking)

    scores = await scorer.frame_scores(
        _asd_track(start_s=1.0, end_s=2.0),
        tmp_path / "audio.wav",
        crops=crops,
        samples=samples,
    )

    assert scores == [0.5]
    assert seen["crops"] == crops
    np.testing.assert_array_equal(seen["audio"], samples[16_000:32_000])


async def test_light_asd_scores_reuses_decoded_samples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.detect.asd import LightAsdScorer

    scorer = object.__new__(LightAsdScorer)
    scorer.crop_provider = lambda _track: [np.zeros((112, 112), dtype=np.uint8)]
    samples = np.zeros(16_000, dtype=np.float32)

    async def no_decode(_path: Path, *, sample_rate: int) -> np.ndarray:
        raise AssertionError("precomputed samples must not be decoded again")

    monkeypatch.setattr("app.detect.asd.decode_audio_async", no_decode)
    monkeypatch.setattr(
        LightAsdScorer,
        "scores_blocking",
        lambda _self, _tracks, _samples, _crops, fps=25.0: [0.25],
    )

    assert await scorer.scores(
        [_asd_track()], tmp_path / "audio.wav", samples=samples
    ) == [0.25]


def test_unknown_backend_fails_full_checks(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import app.checks as checks

    monkeypatch.setattr(settings, "face_backend", "typo")
    errors = validate_backends()
    assert any("UnknownRegistration" in error and "typo" in error for error in errors)

    # The full run fails before touching the database (validate_backends runs
    # before check_schema), so this is safe without a live schema.
    assert checks.run() == 1
    captured = capsys.readouterr()
    assert "backend check found problems" in captured.err
    assert "UnknownRegistration" in captured.err


def test_schema_only_ignores_a_bad_backend_name() -> None:
    script = """
import sys
from app.checks import main

assert main(["--schema-only"]) == 0
loaded = sorted(
    name
    for name in sys.modules
    if name == "app.detect"
    or name.startswith("app.detect.")
    or name == "app.embed"
    or name.startswith("app.embed.")
)
assert not loaded, loaded
print("schema-only did not import backends")
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        env=os.environ | {"DOSSIER_FACE_BACKEND": "typo"},
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.startswith("OK:")
    assert "schema-only did not import backends" in completed.stdout


def test_missing_model_files_fail_before_heavy_imports(tmp_path: Path) -> None:
    from app.detect.asd import LightAsdScorer
    from app.detect.diarize import SherpaDiarizer
    from app.detect.faces import YuNetDetector
    from app.embed.face import ArcFaceEmbedder, SFaceEmbedder
    from app.embed.voice import EcapaOnnxEmbedder, Eres2NetEmbedder, Eres2NetOnnxEmbedder

    missing = tmp_path / "missing.onnx"
    with pytest.raises(RuntimeError, match="missing"):
        YuNetDetector(missing)
    with pytest.raises(RuntimeError, match="missing"):
        SherpaDiarizer(missing, missing)
    with pytest.raises(RuntimeError, match="missing"):
        Eres2NetEmbedder(missing)
    with pytest.raises(RuntimeError, match="missing"):
        Eres2NetOnnxEmbedder(missing)
    with pytest.raises(RuntimeError, match="missing"):
        EcapaOnnxEmbedder(missing)
    with pytest.raises(RuntimeError, match="missing"):
        LightAsdScorer(missing)
    with pytest.raises(RuntimeError, match="not enabled"):
        ArcFaceEmbedder()
    with pytest.raises(RuntimeError, match="missing"):
        ArcFaceEmbedder(missing)
    with pytest.raises(RuntimeError, match="not enabled"):
        SFaceEmbedder()
    with pytest.raises(RuntimeError, match="missing"):
        SFaceEmbedder(missing)


class _FakeOnnxInput:
    def __init__(self, name: str = "data", shape: tuple[object, ...] = (1, 3, 112, 112)):
        self.name = name
        self.shape = list(shape)


class _FakeOnnxSession:
    """Records feeds and returns a fixed output, like an ONNX Runtime session."""

    def __init__(self, output: np.ndarray, *, name: str = "data") -> None:
        self.output = np.asarray(output, dtype=np.float32)
        self.input = _FakeOnnxInput(name=name)
        self.feeds: list[tuple[str, np.ndarray]] = []

    def get_inputs(self) -> list[_FakeOnnxInput]:
        return [self.input]

    def run(self, _outputs: object, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        for name, blob in feeds.items():
            self.feeds.append((name, np.array(blob, copy=True)))
        return [self.output]


def _sface_session(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    output: np.ndarray,
    *,
    name: str = "data",
    shape: tuple[object, ...] = (1, 3, 112, 112),
) -> tuple[Any, _FakeOnnxSession]:
    from app.embed.face import SFaceEmbedder

    session = _FakeOnnxSession(output, name=name)
    session.input.shape = list(shape)
    monkeypatch.setattr("app.embed.face._load_session", lambda _path: session)
    model = tmp_path / "sface.onnx"
    model.write_bytes(b"fake model")
    return SFaceEmbedder(model), session


def test_sface_pads_128_to_512_preserving_cosine(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    raw = np.arange(1, 129, dtype=np.float32)
    embedder, _session = _sface_session(monkeypatch, tmp_path, raw)

    [vector] = embedder.embed_blocking([np.zeros((112, 112, 3), dtype=np.uint8)])

    assert len(vector) == 512
    assert vector[128:] == [0.0] * 384
    unit = raw / np.linalg.norm(raw)
    assert np.asarray(vector[:128]) == pytest.approx(unit, rel=1e-6)
    assert np.linalg.norm(vector) == pytest.approx(1.0)
    padded = np.pad(raw, (0, 384))
    cosine = np.dot(vector, padded) / (
        np.linalg.norm(vector) * np.linalg.norm(padded)
    )
    assert cosine == pytest.approx(1.0)


def test_sface_preprocessing_is_rgb_without_scaling(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    embedder, session = _sface_session(
        monkeypatch, tmp_path, np.ones(128, dtype=np.float32)
    )
    crop = np.zeros((112, 112, 3), dtype=np.uint8)
    crop[:, :, 0] = 10  # B
    crop[:, :, 1] = 20  # G
    crop[:, :, 2] = 30  # R

    embedder.embed_blocking([crop])

    [(name, blob)] = session.feeds
    assert name == "data"
    assert blob.shape == (1, 3, 112, 112)
    assert blob.dtype == np.float32
    # OpenCV's FaceRecognizerSF reference feeds RGB values in 0..255.
    assert blob[0, 0] == pytest.approx(30.0)
    assert blob[0, 1] == pytest.approx(20.0)
    assert blob[0, 2] == pytest.approx(10.0)


def test_sface_runs_the_batch_one_graph_once_per_crop(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    embedder, session = _sface_session(
        monkeypatch, tmp_path, np.ones(128, dtype=np.float32)
    )
    crops = [np.zeros((112, 112, 3), dtype=np.uint8)] * 3

    vectors = embedder.embed_blocking(crops)

    assert len(vectors) == 3
    assert [blob.shape for _name, blob in session.feeds] == [(1, 3, 112, 112)] * 3


def test_face_embedders_expose_raw_output_dimension(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from app.embed.face import (
        FACE_EMBEDDING_DIMENSION,
        SFACE_OUTPUT_DIMENSION,
        ArcFaceEmbedder,
        SFaceEmbedder,
    )

    # The raw width before storage padding: provenance, not the padded 512.
    assert ArcFaceEmbedder.output_dimension == FACE_EMBEDDING_DIMENSION == 512
    embedder, _session = _sface_session(
        monkeypatch, tmp_path, np.ones(128, dtype=np.float32)
    )
    assert SFaceEmbedder.output_dimension == SFACE_OUTPUT_DIMENSION == 128
    assert embedder.output_dimension == 128
    embedder.embed_blocking([np.zeros((112, 112, 3), dtype=np.uint8)])
    assert embedder.output_dimension == 128


def test_sface_accepts_a_512_dimensional_variant(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    raw = np.arange(1, 513, dtype=np.float32)
    embedder, _session = _sface_session(monkeypatch, tmp_path, raw)

    [vector] = embedder.embed_blocking([np.zeros((112, 112, 3), dtype=np.uint8)])

    assert len(vector) == 512
    assert np.linalg.norm(vector) == pytest.approx(1.0)
    # A 512-d variant reports its true raw width, not the 128 default.
    assert embedder.output_dimension == 512


@pytest.mark.parametrize(
    ("output", "needle"),
    [
        (np.zeros(128, dtype=np.float32), "zero vector"),
        (np.ones(64, dtype=np.float32), "64 dimensions"),
        (np.array([np.nan] + [1.0] * 127, dtype=np.float32), "non-finite"),
    ],
)
def test_sface_rejects_bad_outputs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    output: np.ndarray,
    needle: str,
) -> None:
    embedder, _session = _sface_session(monkeypatch, tmp_path, output)

    with pytest.raises(RuntimeError, match=needle):
        embedder.embed_blocking([np.zeros((112, 112, 3), dtype=np.uint8)])


def test_sface_rejects_a_wrong_input_shape(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with pytest.raises(RuntimeError, match="expected"):
        _sface_session(
            monkeypatch,
            tmp_path,
            np.ones(128, dtype=np.float32),
            shape=(1, 1, 112, 112),
        )


def test_sface_rejects_a_wrong_crop_size(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    embedder, _session = _sface_session(
        monkeypatch, tmp_path, np.ones(128, dtype=np.float32)
    )

    with pytest.raises(ValueError, match="112x112"):
        embedder.embed_blocking([np.zeros((96, 96, 3), dtype=np.uint8)])


def test_fetch_models_pins_the_sface_artifact() -> None:
    from tools.fetch_models import ARTIFACTS

    matches = [
        artifact
        for artifact in ARTIFACTS
        if artifact.relative_path.name == "face_recognition_sface_2021dec.onnx"
    ]
    assert len(matches) == 1
    artifact = matches[0]
    assert artifact.url == (
        "https://huggingface.co/opencv/face_recognition_sface/resolve/main/"
        "face_recognition_sface_2021dec.onnx"
    )
    assert artifact.size_bytes == 38_696_353
    assert artifact.sha256 == (
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"
    )


def _asd_artifact():
    from tools.fetch_models import ARTIFACTS

    matches = [
        artifact
        for artifact in ARTIFACTS
        if artifact.relative_path.name == "asd.onnx"
    ]
    assert len(matches) == 1
    return matches[0]


def test_fetch_models_pins_the_asd_artifact_as_local() -> None:
    artifact = _asd_artifact()

    assert artifact.url is None
    assert artifact.size_bytes == 283_290
    assert artifact.sha256 == (
        "14b9882c0f0970ce69eec8610c2d01015284735883271d988b247e69e7f3d4d5"
    )
    assert artifact.manual_hint is not None
    assert "export-asd" in artifact.manual_hint


def test_asd_artifact_verifier_accepts_the_real_file() -> None:
    from tools.fetch_models import _verify

    path = ROOT / "models" / "asd.onnx"
    if not path.is_file():
        pytest.skip("the local asd.onnx export is not present")

    _verify(_asd_artifact(), path)


def test_asd_artifact_verifier_rejects_a_byte_flip(tmp_path: Path) -> None:
    from tools.fetch_models import _verify

    real = ROOT / "models" / "asd.onnx"
    if not real.is_file():
        pytest.skip("the local asd.onnx export is not present")
    data = bytearray(real.read_bytes())
    data[len(data) // 2] ^= 0xFF
    flipped = tmp_path / "asd.onnx"
    flipped.write_bytes(bytes(data))

    with pytest.raises(RuntimeError, match="sha256"):
        _verify(_asd_artifact(), flipped)


def test_check_reports_the_missing_asd_artifact_with_the_export_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from tools.fetch_models import main, missing_artifacts

    assert any(
        artifact.relative_path.name == "asd.onnx"
        for artifact in missing_artifacts(tmp_path)
    )

    assert main(["--check", "--models-dir", str(tmp_path)]) == 1

    captured = capsys.readouterr()
    assert "asd.onnx" in captured.err
    assert "export-asd" in captured.err


def test_check_verifies_a_present_asd_artifact(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from tools.fetch_models import main

    real = ROOT / "models" / "asd.onnx"
    if not real.is_file():
        pytest.skip("the local asd.onnx export is not present")
    (tmp_path / "asd.onnx").write_bytes(real.read_bytes())

    # Other artifacts are still missing, but the present ASD file is verified
    # and is not reported with the export hint again.
    assert main(["--check", "--models-dir", str(tmp_path)]) == 1

    captured = capsys.readouterr()
    assert "export-asd" not in captured.err
    assert "asd.onnx" not in captured.err


def test_fetch_models_skips_the_manual_artifact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import tools.fetch_models as fetch_models

    fetched: list[str] = []

    def fake_fetch(artifact, models_dir, *, force=False, timeout_s=0.0):
        fetched.append(artifact.name)
        return "present"

    monkeypatch.setattr(fetch_models, "fetch", fake_fetch)

    assert fetch_models.main(["--models-dir", str(tmp_path)]) == 0

    assert "Light-ASD active speaker" not in fetched
    captured = capsys.readouterr()
    assert "asd.onnx" in captured.out
    assert "never downloaded" in captured.out


@pytest.mark.parametrize(
    ("module", "factory", "needle"),
    [
        (
            "cv2",
            lambda path: _yunet(path),
            "OpenCV",
        ),
        (
            "sherpa_onnx",
            lambda path: _eres2net(path),
            "sherpa-onnx",
        ),
        (
            "onnxruntime",
            lambda path: _asd(path),
            "onnxruntime",
        ),
    ],
)
def test_missing_optional_dependency_is_a_clear_error(
    module: str, factory, needle: str, tmp_path: Path
) -> None:
    if importlib.util.find_spec(module) is not None:
        pytest.skip(f"{module} is installed; the lazy-import test covers the API image")
    model = tmp_path / "dummy.onnx"
    model.write_bytes(b"not a real model")
    with pytest.raises(RuntimeError, match=needle):
        factory(model)


def _yunet(path: Path):
    from app.detect.faces import YuNetDetector

    return YuNetDetector(path)


def _eres2net(path: Path):
    from app.embed.voice import Eres2NetEmbedder

    return Eres2NetEmbedder(path)


def _asd(path: Path):
    from app.detect.asd import LightAsdScorer

    return LightAsdScorer(path)


def test_eres2net_accepts_stream_only_is_ready(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """sherpa-onnx 2.x requires a stream for ``is_ready``; construction must not call it bare."""

    import types

    class FakeStream:
        def accept_waveform(self, rate: int, samples: np.ndarray) -> None:
            pass

        def input_finished(self) -> None:
            pass

    class FakeExtractor:
        dim = 192

        def __init__(self, config: object) -> None:
            pass

        def is_ready(self, stream: FakeStream) -> bool:
            return True

        def create_stream(self) -> FakeStream:
            return FakeStream()

        def compute(self, stream: FakeStream) -> list[float]:
            return [1.0] + [0.0] * 191

    module = types.ModuleType("sherpa_onnx")
    module.SpeakerEmbeddingExtractorConfig = lambda **kwargs: object()  # type: ignore[attr-defined]
    module.SpeakerEmbeddingExtractor = FakeExtractor  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sherpa_onnx", module)

    model = tmp_path / "voice.onnx"
    model.write_bytes(b"fake model")

    from app.embed.voice import Eres2NetEmbedder

    embedder = Eres2NetEmbedder(model)
    vectors = embedder.embed_blocking([np.ones(16_000, dtype=np.float32)])
    assert len(vectors) == 1
    assert len(vectors[0]) == 192


def _sine(seconds: float, *, amplitude: float = 0.5, frequency: int = 440) -> np.ndarray:
    time = np.arange(int(seconds * 16_000)) / 16_000
    return (amplitude * np.sin(2 * np.pi * frequency * time)).astype(np.float32)


def test_vad_uses_silero_when_configured(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from app.media import vad as vad_module

    model = tmp_path / "silero_vad.onnx"
    model.write_bytes(b"fake model")
    calls: list[tuple[Path, int]] = []

    def fake_silero(
        _samples: np.ndarray, model_path: Path, *, sample_rate: int = 16_000
    ) -> list[tuple[float, float]]:
        calls.append((model_path, sample_rate))
        return [(0.25, 0.5)]

    monkeypatch.setattr(settings, "vad_backend", "silero")
    monkeypatch.setattr(settings, "vad_model_path", model)
    monkeypatch.setattr(vad_module, "silero_available", lambda: True)
    monkeypatch.setattr(vad_module, "_silero_intervals", fake_silero)

    intervals = vad_module.speech_intervals(np.ones(16_000, dtype=np.float32))

    assert intervals == [(0.25, 0.5)]
    assert calls == [(model, 16_000)]


def test_vad_falls_back_to_energy_when_silero_cannot_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from app.media import vad as vad_module

    monkeypatch.setattr(settings, "vad_backend", "silero")
    monkeypatch.setattr(settings, "vad_model_path", tmp_path / "missing.onnx")
    monkeypatch.setattr(vad_module, "silero_available", lambda: False)
    monkeypatch.setattr(
        vad_module,
        "_silero_intervals",
        lambda *_args, **_kwargs: pytest.fail("Silero must not run"),
    )
    samples = np.concatenate([np.zeros(16_000, dtype=np.float32), _sine(1.0), np.zeros(16_000, dtype=np.float32)])

    intervals = vad_module.speech_intervals(samples)

    assert len(intervals) == 1
    assert intervals[0][0] == pytest.approx(1.0, abs=0.05)
    assert intervals[0][1] == pytest.approx(2.0, abs=0.05)


def test_vad_falls_back_when_the_silero_model_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from app.media import vad as vad_module

    def broken(*_args: object, **_kwargs: object) -> list[tuple[float, float]]:
        raise RuntimeError("bad model")

    monkeypatch.setattr(settings, "vad_backend", "silero")
    monkeypatch.setattr(settings, "vad_model_path", tmp_path / "broken.onnx")
    monkeypatch.setattr(vad_module, "silero_available", lambda: True)
    monkeypatch.setattr(vad_module, "_silero_intervals", broken)

    # A model that cannot load must not fail diarization; silence stays empty.
    assert vad_module.speech_intervals(np.zeros(16_000, dtype=np.float32)) == []


def test_energy_vad_backend_never_uses_silero(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from app.media import vad as vad_module

    monkeypatch.setattr(settings, "vad_backend", "energy")
    monkeypatch.setattr(settings, "vad_model_path", tmp_path / "silero.onnx")
    monkeypatch.setattr(vad_module, "silero_available", lambda: True)
    monkeypatch.setattr(
        vad_module,
        "_silero_intervals",
        lambda *_args, **_kwargs: pytest.fail("Silero must not run for the energy backend"),
    )

    assert vad_module.speech_intervals(_sine(1.0))


def test_silero_rejects_non_16k_samples(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from app.media import vad as vad_module

    with pytest.raises(ValueError, match="16000"):
        vad_module._silero_intervals(
            np.zeros(8_000, dtype=np.float32), Path("model.onnx"), sample_rate=8_000
        )

    monkeypatch.setattr(settings, "vad_backend", "silero")
    monkeypatch.setattr(settings, "vad_model_path", tmp_path / "model.onnx")
    monkeypatch.setattr(vad_module, "silero_available", lambda: True)
    with pytest.raises(ValueError, match="16000"):
        vad_module.speech_intervals(
            np.zeros(8_000, dtype=np.float32), sample_rate=8_000
        )


def test_unknown_vad_backend_is_rejected() -> None:
    from pydantic import ValidationError

    from app.config import Settings

    with pytest.raises(ValidationError):
        Settings(vad_backend="webrtc")  # type: ignore[arg-type]
