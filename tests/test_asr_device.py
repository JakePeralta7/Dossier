"""faster-whisper device resolution: explicit CUDA, auto, loud CPU fallback."""

from __future__ import annotations

import logging
import sys
import types
from pathlib import Path
from typing import ClassVar

import pytest

from app.asr.base import AsrArtifacts, cuda_requested
from app.asr.faster_whisper import (
    SNAPSHOT_FILES,
    FasterWhisperTranscriber,
    _cuda_device_count,
    resolve_asr_device,
)


@pytest.mark.parametrize(
    ("device", "expected"),
    [
        ("cuda", True),
        ("cuda:0", True),
        ("cuda:1", True),
        ("CUDA", True),
        (" cuda ", True),
        ("cpu", False),
        ("auto", False),
        ("", False),
    ],
)
def test_cuda_requested(device: str, expected: bool) -> None:
    assert cuda_requested(device) is expected


@pytest.mark.parametrize(
    ("requested", "cuda_count", "expected"),
    [
        ("cpu", 0, ("cpu", "int8")),
        ("cpu", 2, ("cpu", "int8")),
        ("cuda", 1, ("cuda", "float16")),
        ("cuda:0", 2, ("cuda:0", "float16")),
        ("CUDA", 1, ("cuda", "float16")),
        ("cuda", 0, ("cpu", "int8")),
        ("auto", 1, ("cuda", "float16")),
        ("auto", 0, ("cpu", "int8")),
        ("", 1, ("cpu", "int8")),
    ],
)
def test_resolve_asr_device(
    requested: str, cuda_count: int, expected: tuple[str, str]
) -> None:
    assert resolve_asr_device(requested, cuda_count) == expected


def _fake_ctranslate2(monkeypatch: pytest.MonkeyPatch, count: int) -> None:
    def get_count() -> int:
        return count

    module = types.ModuleType("ctranslate2")
    module.get_cuda_device_count = get_count  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ctranslate2", module)


def test_cuda_device_count_probes_ctranslate2(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_ctranslate2(monkeypatch, 3)
    assert _cuda_device_count() == 3


def test_cuda_device_count_is_zero_when_unprobeable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom() -> int:
        raise RuntimeError("no driver")

    module = types.ModuleType("ctranslate2")
    module.get_cuda_device_count = boom  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ctranslate2", module)
    assert _cuda_device_count() == 0

    monkeypatch.setitem(sys.modules, "ctranslate2", None)
    assert _cuda_device_count() == 0


class _FakeWhisperModel:
    calls: ClassVar[list[dict[str, object]]] = []

    def __init__(
        self,
        path: str,
        *,
        device: str,
        compute_type: str,
        local_files_only: bool,
    ) -> None:
        _FakeWhisperModel.calls.append(
            {
                "path": path,
                "device": device,
                "compute_type": compute_type,
                "local_files_only": local_files_only,
            }
        )


@pytest.fixture
def snapshot_dir(tmp_path: Path) -> Path:
    snap = tmp_path / "faster-whisper-large-v3-turbo-ct2-he"
    snap.mkdir()
    for name in SNAPSHOT_FILES:
        (snap / name).touch()
    return snap


@pytest.fixture
def fake_whisper(monkeypatch: pytest.MonkeyPatch) -> type[_FakeWhisperModel]:
    _FakeWhisperModel.calls.clear()
    module = types.ModuleType("faster_whisper")
    module.WhisperModel = _FakeWhisperModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper", module)
    return _FakeWhisperModel


def _artifacts(snap: Path) -> AsrArtifacts:
    return AsrArtifacts(
        whisper=snap,
        sherpa_encoder=Path("encoder.onnx"),
        sherpa_decoder=Path("decoder.onnx"),
        sherpa_tokens=Path("tokens.txt"),
    )


def test_cuda_selects_float16_when_a_device_is_visible(
    monkeypatch: pytest.MonkeyPatch,
    snapshot_dir: Path,
    fake_whisper: type[_FakeWhisperModel],
) -> None:
    _fake_ctranslate2(monkeypatch, 1)
    transcriber = FasterWhisperTranscriber(_artifacts(snapshot_dir), device="cuda")
    assert transcriber.device == "cuda"
    assert transcriber.compute_type == "float16"
    assert fake_whisper.calls == [
        {
            "path": str(snapshot_dir),
            "device": "cuda",
            "compute_type": "float16",
            "local_files_only": True,
        }
    ]


def test_cuda_without_a_visible_device_falls_back_loudly(
    monkeypatch: pytest.MonkeyPatch,
    snapshot_dir: Path,
    fake_whisper: type[_FakeWhisperModel],
    caplog: pytest.LogCaptureFixture,
) -> None:
    _fake_ctranslate2(monkeypatch, 0)
    # The session-scoped migration fixture leaves app loggers disabled.
    monkeypatch.setattr(logging.getLogger("dossier.asr"), "disabled", False)
    with caplog.at_level(logging.WARNING, logger="dossier.asr"):
        transcriber = FasterWhisperTranscriber(_artifacts(snapshot_dir), device="cuda")
    assert transcriber.device == "cpu"
    assert transcriber.compute_type == "int8"
    assert fake_whisper.calls[0]["device"] == "cpu"
    assert fake_whisper.calls[0]["compute_type"] == "int8"
    assert "fallback" in caplog.text
    assert "cuda" in caplog.text
    assert "cpu/int8" in caplog.text


def test_auto_selects_cuda_when_visible(
    monkeypatch: pytest.MonkeyPatch,
    snapshot_dir: Path,
    fake_whisper: type[_FakeWhisperModel],
) -> None:
    del fake_whisper  # the fake is installed by the fixture
    _fake_ctranslate2(monkeypatch, 1)
    transcriber = FasterWhisperTranscriber(_artifacts(snapshot_dir), device="auto")
    assert transcriber.device == "cuda"
    assert transcriber.compute_type == "float16"


def test_auto_without_a_visible_device_falls_back(
    monkeypatch: pytest.MonkeyPatch,
    snapshot_dir: Path,
    fake_whisper: type[_FakeWhisperModel],
    caplog: pytest.LogCaptureFixture,
) -> None:
    del fake_whisper
    _fake_ctranslate2(monkeypatch, 0)
    monkeypatch.setattr(logging.getLogger("dossier.asr"), "disabled", False)
    with caplog.at_level(logging.WARNING, logger="dossier.asr"):
        transcriber = FasterWhisperTranscriber(_artifacts(snapshot_dir), device="auto")
    assert transcriber.device == "cpu"
    assert transcriber.compute_type == "int8"
    assert "fallback" in caplog.text


def test_cpu_device_never_probes_cuda(
    monkeypatch: pytest.MonkeyPatch,
    snapshot_dir: Path,
    fake_whisper: type[_FakeWhisperModel],
) -> None:
    del fake_whisper
    # A broken CTranslate2 must not affect an explicit cpu request: the probe
    # is skipped entirely.
    monkeypatch.setitem(sys.modules, "ctranslate2", None)
    transcriber = FasterWhisperTranscriber(_artifacts(snapshot_dir), device="cpu")
    assert transcriber.device == "cpu"
    assert transcriber.compute_type == "int8"
