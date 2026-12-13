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


@pytest.mark.parametrize(
    "case",
    ["backends", "asr", "labels", "pensieve-check-tool", "schema-only"],
)
def test_import_laziness_harness(case: str) -> None:
    """One subprocess harness for every import-laziness surface.

    A fresh interpreter blocks the heavy libraries at import time (or, for
    the check-tool/schema-only cases, proves the app layer is not imported).
    This replaces the per-file subprocess copies in backends/asr/labels/
    pensieve.
    """
    if case == "backends":
        blocked, modules = HEAVY_MODULES, LAZY_IMPORT_MODULES
        env_extra: dict[str, str] = {}
        script = f"""
import builtins, importlib, sys
blocked = {blocked!r}
real_import = builtins.__import__

def guarded(name, *args, **kwargs):
    if name.split(".")[0] in blocked:
        raise AssertionError(f"module-scope import of {{name}}")
    return real_import(name, *args, **kwargs)

builtins.__import__ = guarded
for module in {modules!r}:
    importlib.import_module(module)
print("ok")
"""
    elif case == "asr":
        script = """
import builtins, importlib
blocked = ("faster_whisper", "ctranslate2", "av", "sherpa_onnx")
real_import = builtins.__import__

def guarded(name, *args, **kwargs):
    if name.split(".")[0] in blocked:
        raise AssertionError(f"module-scope import of {name}")
    return real_import(name, *args, **kwargs)

builtins.__import__ = guarded
for module in ("app.asr", "app.asr.base", "app.asr.faster_whisper",
               "app.asr.sherpa", "app.services.transcribe"):
    importlib.import_module(module)
print("ok")
"""
        env_extra = {}
    elif case == "labels":
        script = """
import builtins, importlib
blocked = ("cv2", "sherpa_onnx", "onnxruntime")
real_import = builtins.__import__

def guarded(name, *args, **kwargs):
    if name.split(".")[0] in blocked:
        raise AssertionError(f"module-scope import of {name}")
    return real_import(name, *args, **kwargs)

builtins.__import__ = guarded
for module in ("app.annotate.rttm", "app.annotate.labels",
               "app.services.labels", "app.services.matches"):
    importlib.import_module(module)
print("ok")
"""
        env_extra = {}
    elif case == "pensieve-check-tool":
        script = f"""
import ast, pathlib
tree = ast.parse(pathlib.Path({str(ROOT / "tools" / "check_pensieve_seed.py")!r}).read_text(encoding="utf-8"))
for node in ast.walk(tree):
    if isinstance(node, ast.Import):
        for alias in node.names:
            assert not alias.name.startswith("app"), alias.name
    elif isinstance(node, ast.ImportFrom):
        assert not (node.module or "").startswith("app"), node.module
print("ok")
"""
        env_extra = {}
    else:  # schema-only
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
        env_extra = {"DOSSIER_FACE_BACKEND": "typo"}

    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        env=os.environ.copy() | env_extra,
    )
    assert completed.returncode == 0, completed.stderr
    if case == "schema-only":
        assert completed.stdout.startswith("OK:")
        assert "schema-only did not import backends" in completed.stdout
    else:
        assert "ok" in completed.stdout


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


def _mfcc_fixture_signal() -> np.ndarray:
    "Deterministic 1 s signal the reference MFCC fixture was made from."

    time = np.arange(16_000, dtype=np.float64) / 16_000.0
    signal = (
        0.30 * np.sin(2 * np.pi * 220 * time)
        + 0.20 * np.sin(2 * np.pi * 1000 * time + 0.3)
        + 0.10 * np.sin(2 * np.pi * 3000 * time + 1.0)
    )
    signal[9600:12000] = 0.0
    return signal.astype(np.float32)


def test_light_asd_mfcc_matches_reference_fixture() -> None:
    """Pinned parity with python_speech_features mfcc() defaults.

    tests/fixtures/asd_mfcc_reference.npy was generated once from the
    reference library (defaults: 26 mel filters over 0-8000 Hz, rectangular
    window, pre-emphasis 0.97, lifter 22, c0 = log frame energy, ceil frame
    count with a zero-padded tail) on _mfcc_fixture_signal. The tolerance
    covers only the float32 output cast (atol=rtol=1e-4); the old front end
    (40 filters, Hamming, no pre-emphasis/lifter, DCT c0) differs by ~12.65
    mean / 70.9 max absolute on real audio and fails this test.
    """

    from app.detect.asd import mfcc

    fixture = Path(__file__).parent / "fixtures" / "asd_mfcc_reference.npy"
    expected = np.load(fixture)

    features = mfcc(_mfcc_fixture_signal())

    assert features.shape == expected.shape == (99, 13)
    np.testing.assert_allclose(features, expected, atol=1e-4, rtol=1e-4)


def test_light_asd_device_provider_selection() -> None:
    from app.detect.asd import _onnx_providers, _torch_device

    cpu = ["CPUExecutionProvider"]
    both = ["CUDAExecutionProvider", "CPUExecutionProvider"]

    assert _onnx_providers(None, both) == cpu
    assert _onnx_providers("cpu", both) == cpu
    assert _onnx_providers("", both) == cpu
    assert _onnx_providers("cuda", both) == both
    assert _onnx_providers("CUDA", both) == both
    assert _onnx_providers("cuda:1", both) == [
        ("CUDAExecutionProvider", {"device_id": 1}),
        "CPUExecutionProvider",
    ]
    assert _onnx_providers("2", both) == [
        ("CUDAExecutionProvider", {"device_id": 2}),
        "CPUExecutionProvider",
    ]
    # GPU-less host: CUDA requested but unavailable -> CPU fallback.
    assert _onnx_providers("cuda", cpu) == cpu
    assert _torch_device(None) == "cpu"
    assert _torch_device("cpu") == "cpu"
    assert _torch_device("cuda") == "cuda"
    assert _torch_device("cuda:3") == "cuda:3"
    assert _torch_device("3") == "cuda:3"


def test_light_asd_cuda_requested_but_absent_fails_loudly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys
    import types

    from app.detect.asd import LightAsdScorer

    class FakeSession:
        def __init__(self, providers: list[str]) -> None:
            self._providers = providers

        def get_providers(self) -> list[str]:
            return list(self._providers)

    def fake_module(available: list[str], bind_cuda: bool) -> types.ModuleType:
        module = types.ModuleType("onnxruntime")
        module.get_available_providers = lambda: list(available)  # type: ignore[attr-defined]

        def make_session(_path: str, providers: Any = None) -> FakeSession:
            if bind_cuda:
                return FakeSession(["CUDAExecutionProvider", "CPUExecutionProvider"])
            return FakeSession(["CPUExecutionProvider"])

        module.InferenceSession = make_session  # type: ignore[attr-defined]
        return module

    model = tmp_path / "asd.onnx"
    model.write_bytes(b"fake")

    # CUDA requested but absent from this build: hard failure, no session.
    monkeypatch.setitem(
        sys.modules, "onnxruntime", fake_module(["CPUExecutionProvider"], False)
    )
    with pytest.raises(RuntimeError, match="CUDA execution provider is unavailable"):
        LightAsdScorer(model, device="cuda")
    # The cpu/default configuration on the same build still constructs.
    assert LightAsdScorer(model, device="cpu")._session is not None
    # Provider listed but CUDA libs missing (binds CPU only): also loud.
    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        fake_module(["CUDAExecutionProvider", "CPUExecutionProvider"], False),
    )
    with pytest.raises(RuntimeError, match="did not bind"):
        LightAsdScorer(model, device="cuda:0")
    # Provider present and binding: constructs.
    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        fake_module(["CUDAExecutionProvider", "CPUExecutionProvider"], True),
    )
    assert LightAsdScorer(model, device="cuda")._session is not None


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


@pytest.mark.parametrize(
    ("method", "precomputed"),
    [
        ("frame_scores", False),
        ("frame_scores", True),
        ("scores", False),
        ("scores", True),
    ],
)
async def test_light_asd_provider_vs_precomputed_and_aggregation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    precomputed: bool,
) -> None:
    """Provider/precomputed crops x frame_scores/scores, sliced audio only."""
    from app.detect.asd import LightAsdScorer

    scorer = object.__new__(LightAsdScorer)
    samples = np.arange(48_000, dtype=np.float32)
    crops = [np.zeros((112, 112), dtype=np.uint8)]
    seen: dict[str, Any] = {}

    scorer.crop_provider = lambda _track: crops

    async def fake_decode(_path: Path, *, sample_rate: int) -> np.ndarray:
        assert not precomputed, "precomputed samples must not be decoded again"
        assert sample_rate == 16_000
        return samples

    def fake_frame_blocking(_self, crops_arg, audio_arg, *, fps=25.0):  # type: ignore[no-untyped-def]
        seen["crops"] = list(crops_arg)
        seen["audio"] = audio_arg
        seen["fps"] = fps
        if method == "scores":
            return np.asarray([0.2, 0.4, 0.9], dtype=np.float32)
        return np.asarray([0.25, 0.75], dtype=np.float32)

    monkeypatch.setattr("app.detect.asd.decode_audio_async", fake_decode)
    monkeypatch.setattr(LightAsdScorer, "frame_scores_blocking", fake_frame_blocking)
    if method == "scores" and precomputed:
        # The scores-with-samples path delegates to scores_blocking directly.
        monkeypatch.setattr(
            LightAsdScorer,
            "scores_blocking",
            lambda _self, _tracks, _samples, _crops, fps=25.0: [0.25],
        )

    kwargs: dict[str, Any] = {}
    if precomputed:
        kwargs["samples"] = samples
        if method == "frame_scores":
            kwargs["crops"] = crops
    track = _asd_track(start_s=1.0, end_s=2.0)
    if method == "frame_scores":
        scores = await scorer.frame_scores(track, tmp_path / "audio.wav", **kwargs)
        assert scores == [0.25, 0.75]
        assert seen["crops"] == crops
        assert seen["fps"] == 25.0
        np.testing.assert_array_equal(seen["audio"], samples[16_000:32_000])
    else:
        result = await scorer.scores([track], tmp_path / "audio.wav", **kwargs)
        if precomputed:
            assert result == [0.25]
        else:
            # Mean of frame scores [0.2, 0.4, 0.9] is 0.5.
            assert result == [pytest.approx(0.5)]


async def test_light_asd_frame_scores_requires_a_crop_provider(
    tmp_path: Path,
) -> None:
    from app.detect.asd import LightAsdScorer

    scorer = object.__new__(LightAsdScorer)
    scorer.crop_provider = None

    with pytest.raises(RuntimeError, match="face crops"):
        await scorer.frame_scores(_asd_track(), tmp_path / "audio.wav")


def test_validate_backends_smoke_dimensions_and_unknown(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import app.checks as checks
    from app.detect.registry import ASD_BACKENDS, DIARIZERS, FACE_DETECTORS
    from app.embed.registry import FACE_EMBEDDERS, VOICE_EMBEDDERS

    # Registry defaults (folded in from the former standalone registry test;
    # this is also the keeper for the ecapa-onnx registration assert).
    assert "yunet" in FACE_DETECTORS
    assert "sherpa" in DIARIZERS
    assert "light-asd" in ASD_BACKENDS
    assert "eres2net" in VOICE_EMBEDDERS
    assert "eres2net-onnx" in VOICE_EMBEDDERS
    assert "ecapa-onnx" in VOICE_EMBEDDERS
    assert "arcface" in FACE_EMBEDDERS
    assert "sface" in FACE_EMBEDDERS

    # Dimension contract against the ORM vector columns (folded in from the
    # former standalone dimensions test).
    assert expected_embedding_dimension("voice") == 192
    assert expected_embedding_dimension("face") == 512
    assert embedder_dimension_errors("voice", 192) == []
    assert embedder_dimension_errors("face", 512) == []
    assert embedder_dimension_errors("voice", 128)
    assert embedder_dimension_errors("voice", None)
    with pytest.raises(ValueError):
        expected_embedding_dimension("audio")

    # Smoke: the configured defaults validate cleanly.
    assert validate_backends() == []

    monkeypatch.setattr(settings, "face_backend", "typo")
    errors = validate_backends()
    assert any("UnknownRegistration" in error and "typo" in error for error in errors)

    # The full run fails before touching the database (validate_backends runs
    # before check_schema), so this is safe without a live schema.
    assert checks.run() == 1
    captured = capsys.readouterr()
    assert "backend check found problems" in captured.err
    assert "UnknownRegistration" in captured.err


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

    # A batch runs the graph once per crop (folded in from the former
    # one-graph-per-crop test).
    session.feeds.clear()
    vectors = embedder.embed_blocking([crop] * 3)
    assert len(vectors) == 3
    assert [b.shape for _n, b in session.feeds] == [(1, 3, 112, 112)] * 3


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


@pytest.mark.parametrize(
    "case",
    ["sface", "asd-local", "ecapa-bundled", "faster-whisper-default", "faster-whisper-hebrew", "sherpa-fallback"],
)
def test_fetch_model_pins(case: str) -> None:
    """The one pin table: every fetch-model artifact pin lives here."""
    from tools.fetch_models import ARTIFACTS

    by_path = {artifact.relative_path.as_posix(): artifact for artifact in ARTIFACTS}

    def only(filename: str):
        matches = [a for a in ARTIFACTS if a.relative_path.name == filename]
        assert len(matches) == 1
        return matches[0]

    if case == "sface":
        artifact = only("face_recognition_sface_2021dec.onnx")
        assert artifact.url == (
            "https://huggingface.co/opencv/face_recognition_sface/resolve/"
            "3d7082438a6e4551e840c9b2bb60b71e8da4b524/"
            "face_recognition_sface_2021dec.onnx"
        )
        assert artifact.size_bytes == 38_696_353
        assert artifact.sha256 == (
            "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"
        )
    elif case == "asd-local":
        artifact = only("asd.onnx")
        assert artifact.url is None
        assert artifact.size_bytes == 283_290
        assert artifact.sha256 == (
            "14b9882c0f0970ce69eec8610c2d01015284735883271d988b247e69e7f3d4d5"
        )
        assert artifact.manual_hint is not None
        assert "export-asd" in artifact.manual_hint
    elif case == "ecapa-bundled":
        from app.services.model_download import BUNDLED_MODEL_ASSETS_DIR, _verify

        artifact = only("ecapa.onnx")
        assert artifact.url is None  # manual/bundled, like Light-ASD
        assert artifact.sha256 == (
            "5e53ed4fe12e4beb9e8d596ea1a16dde96a53070c03b6d9f1d1b13478b8599b4"
        )
        assert artifact.size_bytes == 83_631_339
        bundled = BUNDLED_MODEL_ASSETS_DIR / artifact.relative_path
        assert bundled.is_file()
        _verify(artifact, bundled)  # raises unless size+sha256 match the pin
    elif case == "faster-whisper-default":
        default = [p for p in by_path if p.startswith("faster-whisper-large-v3-turbo-ct2/")]
        hebrew = [
            p for p in by_path if p.startswith("faster-whisper-large-v3-turbo-ct2-he/")
        ]
        assert len(default) == len(hebrew) == 5
        model = by_path["faster-whisper-large-v3-turbo-ct2/model.bin"]
        assert model.url == (
            "https://huggingface.co/deepdml/faster-whisper-large-v3-turbo-ct2/"
            "resolve/4df90f75321148c3a29a9e2351b7ddf8f5b115a8/model.bin"
        )
        assert model.size_bytes == 1_617_884_929
        assert model.sha256 == (
            "e76620f83d5f5b69efd3d87e3dc180c1bd21df9fbebacfd4335e5e1efcc018da"
        )
        for name in ("tokenizer.json", "vocabulary.json"):
            assert (
                by_path[f"faster-whisper-large-v3-turbo-ct2/{name}"].sha256
                == by_path[f"faster-whisper-large-v3-turbo-ct2-he/{name}"].sha256
            )
    elif case == "faster-whisper-hebrew":
        hebrew_model = by_path["faster-whisper-large-v3-turbo-ct2-he/model.bin"]
        assert hebrew_model.url == (
            "https://huggingface.co/ivrit-ai/whisper-large-v3-turbo-ct2/resolve/"
            "72ad623a37947395efcc3933132353790e5a12f5/model.bin"
        )
        assert hebrew_model.size_bytes == 1_617_884_968
        assert hebrew_model.sha256 == (
            "db2a2265aa012c16c7db9edda3d699c99f984efdd3f2e22a72a8ce7e9720f3a2"
        )
    else:  # sherpa-fallback
        paths = {
            path
            for path in by_path
            if path.startswith("sherpa-onnx-whisper-small/")
        }
        assert paths == {
            "sherpa-onnx-whisper-small/small-encoder.int8.onnx",
            "sherpa-onnx-whisper-small/small-decoder.int8.onnx",
            "sherpa-onnx-whisper-small/small-tokens.txt",
        }


def test_verify_rejects_a_synthetic_byte_flip(tmp_path: Path) -> None:
    """_verify on synthetic bytes: accepts the pin, rejects flip/size drift."""
    import hashlib

    from app.services.model_download import ModelArtifact, _verify

    payload = b"synthetic-asd-bytes" * 16
    artifact = ModelArtifact(
        name="synthetic",
        url=None,
        relative_path=Path("synthetic.onnx"),
        sha256=hashlib.sha256(payload).hexdigest(),
        size_bytes=len(payload),
    )
    good = tmp_path / "synthetic.onnx"
    good.write_bytes(payload)
    _verify(artifact, good)

    flipped_data = bytearray(payload)
    flipped_data[len(flipped_data) // 2] ^= 0xFF
    flipped = tmp_path / "flipped.onnx"
    flipped.write_bytes(bytes(flipped_data))
    with pytest.raises(RuntimeError, match="sha256"):
        _verify(artifact, flipped)

    wrong_size = tmp_path / "short.onnx"
    wrong_size.write_bytes(payload[:-1])
    with pytest.raises(RuntimeError, match="bytes"):
        _verify(artifact, wrong_size)


def test_asd_real_file_verifies_when_present(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Opt-in real-file case: skipped when the local ASD export is absent."""
    from tools.fetch_models import ARTIFACTS, _verify, main

    real = ROOT / "models" / "asd.onnx"
    if not real.is_file():
        pytest.skip("the local asd.onnx export is not present")
    matches = [a for a in ARTIFACTS if a.relative_path.name == "asd.onnx"]
    assert len(matches) == 1
    _verify(matches[0], real)

    (tmp_path / "asd.onnx").write_bytes(real.read_bytes())
    assert main(["--check", "--models-dir", str(tmp_path)]) == 1
    captured = capsys.readouterr()
    assert "export-asd" not in captured.err
    assert "asd.onnx" not in captured.err


@pytest.mark.parametrize(
    ("missing_path", "err_needles"),
    [
        ("asd.onnx", ("asd.onnx", "export-asd")),
        (
            "faster-whisper-large-v3-turbo-ct2/model.bin",
            ("faster-whisper large-v3-turbo config.json",),
        ),
    ],
)
def test_check_reports_missing_artifacts(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    missing_path: str,
    err_needles: tuple[str, ...],
) -> None:
    from tools.fetch_models import main, missing_artifacts

    missing = {a.relative_path.as_posix() for a in missing_artifacts(tmp_path)}
    assert missing_path in missing
    if missing_path.startswith("faster-whisper"):
        assert "faster-whisper-large-v3-turbo-ct2-he/config.json" in missing

    assert main(["--check", "--models-dir", str(tmp_path)]) == 1
    captured = capsys.readouterr()
    for needle in err_needles:
        assert needle in captured.err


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


@pytest.mark.parametrize(
    "case",
    [
        "silero-configured",
        "silero-unavailable-falls-back",
        "silero-model-fails-falls-back",
        "energy-never-uses-silero",
    ],
)
def test_vad_backend_selection(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, case: str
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

    def broken(*_args: object, **_kwargs: object) -> list[tuple[float, float]]:
        raise RuntimeError("bad model")

    def must_not_run(*_args: object, **_kwargs: object) -> list[tuple[float, float]]:
        raise AssertionError("Silero must not run")

    if case == "energy-never-uses-silero":
        monkeypatch.setattr(settings, "vad_backend", "energy")
        monkeypatch.setattr(vad_module, "silero_available", lambda: True)
        monkeypatch.setattr(vad_module, "_silero_intervals", must_not_run)
        intervals = vad_module.speech_intervals(_sine(1.0))
        assert len(intervals) == 1
        assert intervals[0][0] == pytest.approx(0.0, abs=0.1)
        assert intervals[0][1] == pytest.approx(1.0, abs=0.1)
        return

    monkeypatch.setattr(settings, "vad_backend", "silero")
    monkeypatch.setattr(settings, "vad_model_path", model)

    if case == "silero-configured":
        monkeypatch.setattr(vad_module, "silero_available", lambda: True)
        monkeypatch.setattr(vad_module, "_silero_intervals", fake_silero)
        intervals = vad_module.speech_intervals(np.ones(16_000, dtype=np.float32))
        assert intervals == [(0.25, 0.5)]
        assert calls == [(model, 16_000)]
    elif case == "silero-unavailable-falls-back":
        monkeypatch.setattr(vad_module, "silero_available", lambda: False)
        monkeypatch.setattr(vad_module, "_silero_intervals", must_not_run)
        samples = np.concatenate(
            [np.zeros(16_000, dtype=np.float32), _sine(1.0), np.zeros(16_000, dtype=np.float32)]
        )
        intervals = vad_module.speech_intervals(samples)
        assert len(intervals) == 1
        assert intervals[0][0] == pytest.approx(1.0, abs=0.05)
        assert intervals[0][1] == pytest.approx(2.0, abs=0.05)
    else:  # silero-model-fails-falls-back: a bad model must not fail diarization
        monkeypatch.setattr(vad_module, "silero_available", lambda: True)
        monkeypatch.setattr(vad_module, "_silero_intervals", broken)
        assert vad_module.speech_intervals(np.zeros(16_000, dtype=np.float32)) == []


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
