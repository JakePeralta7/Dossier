"""Local ASR: SRT cues, backend selection and the two adapters.

No test downloads a model. The faster-whisper and sherpa-onnx modules are
stubbed in ``sys.modules``, missing artifacts are proven with an empty temp
directory, and the optional real-model tests skip unless
``DOSSIER_ASR_MODEL_PATH`` points at a fetched snapshot and the ``asr`` extra is
installed (the Hebrew case also needs a fixture path).
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import types
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from app.annotate.srt import (
    MAX_LAG_S,
    Cue,
    SrtParseError,
    build_cues,
    clean_text,
    format_srt,
    format_timestamp,
    parse_srt,
    parse_timestamp,
    split_text,
)
from app.asr.base import (
    AsrArtifacts,
    AsrBackendError,
    TranscriptSegment,
    create_transcriber,
)
from app.asr.faster_whisper import SNAPSHOT_FILES, FasterWhisperTranscriber
from app.asr.sherpa import MAX_CHUNK_S, SherpaWhisperTranscriber, speech_chunks
from app.config import Settings
from app.core.exceptions import InvalidOperationError
from app.media.audio import (
    extract_audio_stream,
    extract_audio_streams,
    extract_wav,
    read_pcm16_wav,
)
from tests.media_fixtures import make_video, require_ffmpeg

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ srt


def test_split_text_respects_the_cap_and_prefers_sentence_ends() -> None:
    text = "Hello world. This is a longer sentence, with a clause, and more words."

    pieces = split_text(text, max_chars=20)

    assert all(len(piece) <= 20 for piece in pieces)
    assert " ".join(pieces) == text
    # The cut after the sentence end wins over the later plain word boundary.
    assert pieces[0] == "Hello world."


def test_split_text_cuts_a_word_longer_than_the_cap() -> None:
    pieces = split_text("x" * 25, max_chars=10)

    assert [len(piece) for piece in pieces] == [10, 10, 5]


def test_build_cues_splits_long_segments_under_the_cap() -> None:
    segments = [
        TranscriptSegment(
            start_s=0.0,
            end_s=10.0,
            text="Hello world. This is a longer sentence, with a clause, and more words.",
        )
    ]

    cues = build_cues(segments, max_chars=20, cps=15)

    assert len(cues) > 1
    assert all(len(cue.text) <= 20 for cue in cues)
    assert " ".join(cue.text for cue in cues) == (
        "Hello world. This is a longer sentence, with a clause, and more words."
    )


def test_build_cues_punctuation_is_the_preferred_break() -> None:
    cues = build_cues(
        [TranscriptSegment(0.0, 6.0, "First sentence. Second sentence.")],
        max_chars=20,
        cps=100,
    )

    assert [cue.text for cue in cues] == ["First sentence.", "Second sentence."]


def test_build_cues_applies_the_reading_speed() -> None:
    cues = build_cues(
        [TranscriptSegment(0.0, 0.1, "Hello captions")], max_chars=42, cps=10
    )

    assert len(cues) == 1
    assert cues[0].end_s - cues[0].start_s >= len("Hello captions") / 10


def test_build_cues_never_lags_a_later_cue_by_more_than_the_cap() -> None:
    cues = build_cues(
        [
            TranscriptSegment(0.0, 0.1, "x" * 50),
            TranscriptSegment(0.2, 0.4, "next"),
        ],
        max_chars=50,
        cps=10,
    )

    assert len(cues) == 2
    assert cues[0].end_s <= 0.2 + MAX_LAG_S
    assert cues[0].end_s <= cues[1].start_s


def test_build_cues_keeps_hebrew_text() -> None:
    text = 'שלום עולם, מה שלומך? "טוב מאוד".'

    cues = build_cues([TranscriptSegment(0.0, 3.0, text)], max_chars=18, cps=10)

    joined = " ".join(cue.text for cue in cues)
    assert "שלום" in joined and "מה שלומך" in joined
    assert all(len(cue.text) <= 18 for cue in cues)
    assert any("\u05d0" <= char <= "\u05ea" for cue in cues for char in cue.text)


def test_build_cues_skips_empty_segments() -> None:
    cues = build_cues(
        [
            TranscriptSegment(0.0, 1.0, ""),
            TranscriptSegment(1.0, 2.0, "   \n "),
            TranscriptSegment(2.0, 3.0, "\x00\u200b"),
        ],
        max_chars=42,
        cps=15,
    )

    assert cues == []


def test_build_cues_orders_by_time() -> None:
    cues = build_cues(
        [
            TranscriptSegment(5.0, 6.0, "later"),
            TranscriptSegment(0.0, 1.0, "first"),
        ],
        max_chars=42,
        cps=100,
    )

    assert [cue.text for cue in cues] == ["first", "later"]
    assert [cue.start_s for cue in cues] == sorted(cue.start_s for cue in cues)


def test_build_cues_are_monotonic_and_never_overlap() -> None:
    segments = [
        TranscriptSegment(index * 0.5, index * 0.5 + 0.6, "word " * 10)
        for index in range(6)
    ]

    cues = build_cues(segments, max_chars=15, cps=20)

    assert cues
    for previous, current in zip(cues, cues[1:], strict=False):
        assert previous.end_s <= current.start_s
        assert previous.start_s < previous.end_s
        assert current.start_s < current.end_s


def test_build_cues_bounds_the_last_cue_by_the_duration() -> None:
    cues = build_cues(
        [TranscriptSegment(0.0, 100.0, "short")],
        max_chars=42,
        cps=1,
        duration_s=5.0,
    )

    assert cues[-1].end_s <= 5.0
    # Even a timestamp past the end is clamped; the minimum cue length wins.
    late = build_cues(
        [TranscriptSegment(10.0, 11.0, "late")],
        max_chars=42,
        cps=1,
        duration_s=1.0,
    )
    assert late[0].end_s == pytest.approx(10.001)


def test_build_cues_rejects_invalid_limits() -> None:
    with pytest.raises(ValueError, match="max_chars"):
        build_cues([], max_chars=0, cps=15)
    with pytest.raises(ValueError, match="cps"):
        build_cues([], max_chars=42, cps=0)


def test_redact_paths_removes_host_paths_but_keeps_urls_and_fractions() -> None:
    from app.core.redact import redact_paths

    text = (
        "cannot open C:\\data\\models\\x.bin or /data/models/x.bin; "
        "see https://example.com/a/b and 1/2 km/h"
    )

    assert redact_paths(text) == (
        "cannot open <path> or <path>; see https://example.com/a/b and 1/2 km/h"
    )


def test_build_cues_treats_the_hebrew_sof_pasuq_as_a_sentence_end() -> None:
    cues = build_cues(
        [TranscriptSegment(0.0, 6.0, "ראשון׃ שני שלישי")], max_chars=12, cps=100
    )

    assert cues[0].text == "ראשון׃"


def test_clean_text_strips_control_markup_and_invisible_characters() -> None:
    assert clean_text("a\x00b\tc\n<i>d</i> {\\an8}e\u200b") == "ab c d e"


def test_srt_round_trip_preserves_text_and_times() -> None:
    cues = build_cues(
        [
            TranscriptSegment(0.0, 1.5, "Hello there."),
            TranscriptSegment(1.6, 2.5, "שלום, מה שלומך?"),
        ],
        max_chars=12,
        cps=10,
    )

    parsed = parse_srt(format_srt(cues))

    assert [(cue.start_s, cue.end_s, cue.text) for cue in parsed] == [
        (cue.start_s, cue.end_s, cue.text) for cue in cues
    ]


def test_format_timestamp_is_hours_minutes_seconds_millis() -> None:
    assert format_timestamp(0) == "00:00:00,000"
    assert format_timestamp(3661.5) == "01:01:01,500"
    assert parse_timestamp("01:01:01,500") == pytest.approx(3661.5)
    assert parse_timestamp("00:00:02.250") == pytest.approx(2.25)


def test_format_srt_of_no_cues_is_empty() -> None:
    assert format_srt([]) == ""


def test_parse_srt_accepts_a_dot_separator_and_a_bom() -> None:
    text = "\ufeff1\r\n00:00:00.500 --> 00:00:02.000\r\nHello world\r\n"

    assert parse_srt(text) == [Cue(0.5, 2.0, "Hello world")]


def test_parse_srt_rejects_a_block_without_timing() -> None:
    with pytest.raises(SrtParseError, match="timing"):
        parse_srt("1\njust text\n")


def test_parse_srt_rejects_a_malformed_timing_line() -> None:
    with pytest.raises(SrtParseError, match="invalid timing"):
        parse_srt("1\n00:00:xx --> 00:00:02,000\nHello\n")


# ------------------------------------------------------------------ fetch pins


def test_fetch_models_pins_both_faster_whisper_snapshots() -> None:
    from tools.fetch_models import ARTIFACTS

    by_path = {artifact.relative_path.as_posix(): artifact for artifact in ARTIFACTS}
    default = [
        artifact
        for path, artifact in by_path.items()
        if path.startswith("faster-whisper-large-v3-turbo-ct2/")
    ]
    hebrew = [
        artifact
        for path, artifact in by_path.items()
        if path.startswith("faster-whisper-large-v3-turbo-ct2-he/")
    ]
    assert len(default) == len(hebrew) == 5
    model = by_path["faster-whisper-large-v3-turbo-ct2/model.bin"]
    assert model.url == (
        "https://huggingface.co/deepdml/faster-whisper-large-v3-turbo-ct2/"
        "resolve/main/model.bin"
    )
    assert model.size_bytes == 1_617_884_929
    assert model.sha256 == (
        "e76620f83d5f5b69efd3d87e3dc180c1bd21df9fbebacfd4335e5e1efcc018da"
    )
    hebrew_model = by_path["faster-whisper-large-v3-turbo-ct2-he/model.bin"]
    assert hebrew_model.url == (
        "https://huggingface.co/ivrit-ai/whisper-large-v3-turbo-ct2/resolve/main/model.bin"
    )
    assert hebrew_model.size_bytes == 1_617_884_968
    assert hebrew_model.sha256 == (
        "db2a2265aa012c16c7db9edda3d699c99f984efdd3f2e22a72a8ce7e9720f3a2"
    )
    # The brief pins these two as byte-identical between the snapshots.
    for name in ("tokenizer.json", "vocabulary.json"):
        assert (
            by_path[f"faster-whisper-large-v3-turbo-ct2/{name}"].sha256
            == by_path[f"faster-whisper-large-v3-turbo-ct2-he/{name}"].sha256
        )


def test_fetch_models_pins_the_sherpa_whisper_fallback() -> None:
    from tools.fetch_models import ARTIFACTS

    paths = {
        artifact.relative_path.as_posix()
        for artifact in ARTIFACTS
        if artifact.relative_path.as_posix().startswith("sherpa-onnx-whisper-small/")
    }
    assert paths == {
        "sherpa-onnx-whisper-small/small-encoder.int8.onnx",
        "sherpa-onnx-whisper-small/small-decoder.int8.onnx",
        "sherpa-onnx-whisper-small/small-tokens.txt",
    }


def test_fetch_models_check_reports_the_asr_snapshots_missing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from tools.fetch_models import main, missing_artifacts

    missing = {artifact.relative_path.as_posix() for artifact in missing_artifacts(tmp_path)}
    assert "faster-whisper-large-v3-turbo-ct2/model.bin" in missing
    assert "faster-whisper-large-v3-turbo-ct2-he/config.json" in missing

    assert main(["--check", "--models-dir", str(tmp_path)]) == 1

    captured = capsys.readouterr()
    assert "faster-whisper large-v3-turbo config.json" in captured.err


# ------------------------------------------------------------------ settings


def test_asr_settings_defaults() -> None:
    settings = Settings(_env_file=None)

    assert settings.asr_backend == "faster-whisper"
    assert settings.asr_language is None
    assert settings.asr_device == "cpu"
    assert settings.asr_max_chars_per_cue == 42
    assert settings.asr_cps == 15.0
    assert settings.asr_model_path == Path("/data/models/faster-whisper-large-v3-turbo-ct2")
    assert settings.asr_hebrew_model_path == Path(
        "/data/models/faster-whisper-large-v3-turbo-ct2-he"
    )


def test_asr_settings_rebase_on_models_dir(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, models_dir=tmp_path)

    assert settings.asr_model_path == tmp_path / "faster-whisper-large-v3-turbo-ct2"
    assert settings.asr_sherpa_encoder == (
        tmp_path / "sherpa-onnx-whisper-small/small-encoder.int8.onnx"
    )


@pytest.mark.parametrize("value", ["", "  ", "auto", "AUTO"])
def test_blank_or_auto_asr_language_means_detect(value: str) -> None:
    assert Settings(_env_file=None, asr_language=value).asr_language is None


def test_an_explicit_asr_language_is_normalized() -> None:
    assert Settings(_env_file=None, asr_language=" HE ").asr_language == "he"


def test_an_invalid_asr_language_fails_at_startup() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        Settings(_env_file=None, asr_language="hebrew")


def test_an_unknown_asr_backend_fails_at_startup() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        Settings(_env_file=None, asr_backend="whisper-cpp")


# ------------------------------------------------------------------ import surface


def test_importing_the_asr_stack_needs_no_runtime_library() -> None:
    """The API image has no asr extra: these imports must stay lazy."""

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


# ------------------------------------------------------------------ backend selection


def _artifacts(tmp_path: Path, *, whisper: Path | None = None) -> AsrArtifacts:
    return AsrArtifacts(
        whisper=whisper if whisper is not None else tmp_path / "whisper",
        sherpa_encoder=tmp_path / "small-encoder.int8.onnx",
        sherpa_decoder=tmp_path / "small-decoder.int8.onnx",
        sherpa_tokens=tmp_path / "small-tokens.txt",
    )


def _snapshot(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for name in SNAPSHOT_FILES:
        (directory / name).write_bytes(b"stub")
    return directory


def test_an_unsupported_backend_is_a_domain_error_without_a_path(
    tmp_path: Path,
) -> None:
    with pytest.raises(InvalidOperationError, match="unsupported ASR backend") as excinfo:
        create_transcriber("whisper-cpp", _artifacts(tmp_path))

    assert str(tmp_path) not in str(excinfo.value)
    assert "faster-whisper" in str(excinfo.value)


def test_a_missing_whisper_snapshot_is_a_clear_domain_error(tmp_path: Path) -> None:
    with pytest.raises(AsrBackendError, match="incomplete") as excinfo:
        create_transcriber("faster-whisper", _artifacts(tmp_path))

    assert "model.bin" in str(excinfo.value)
    assert str(tmp_path) not in str(excinfo.value)


def test_a_missing_sherpa_triple_is_a_clear_domain_error(tmp_path: Path) -> None:
    with pytest.raises(AsrBackendError, match="incomplete") as excinfo:
        create_transcriber("sherpa", _artifacts(tmp_path))

    assert "encoder" in str(excinfo.value)
    assert str(tmp_path) not in str(excinfo.value)


# ------------------------------------------------------------------ faster-whisper


def install_faster_whisper(
    monkeypatch: pytest.MonkeyPatch,
    *,
    segments: tuple[tuple[float, float, str], ...] = ((0.5, 1.5, " Hello "),),
    language: str = "he",
    duration: float = 12.5,
    load_error: Exception | None = None,
    transcribe_error: Exception | None = None,
) -> dict[str, list[Any]]:
    seen: dict[str, list[Any]] = {"load": [], "transcribe": []}

    class FakeModel:
        def __init__(self, model: str, **kwargs: Any) -> None:
            if load_error is not None:
                raise load_error
            seen["load"].append((model, kwargs))

        def transcribe(self, audio: str, **kwargs: Any) -> Any:
            if transcribe_error is not None:
                raise transcribe_error
            seen["transcribe"].append((audio, kwargs))
            rows = [
                SimpleNamespace(start=start, end=end, text=text)
                for start, end, text in segments
            ]
            return iter(rows), SimpleNamespace(language=language, duration=duration)

    module = types.ModuleType("faster_whisper")
    module.WhisperModel = FakeModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper", module)
    return seen


def test_faster_whisper_loads_the_local_snapshot(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    snapshot = _snapshot(tmp_path / "faster-whisper-large-v3-turbo-ct2")
    seen = install_faster_whisper(monkeypatch)

    transcriber = FasterWhisperTranscriber(_artifacts(tmp_path, whisper=snapshot))

    ((model_path, kwargs),) = seen["load"]
    assert model_path == str(snapshot)
    assert kwargs["device"] == "cpu"
    assert kwargs["compute_type"] == "int8"
    assert kwargs["local_files_only"] is True
    assert transcriber.model == "faster-whisper-large-v3-turbo-ct2"


def test_faster_whisper_maps_segments_and_detected_language(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    install_faster_whisper(
        monkeypatch,
        segments=((0.5, 1.5, " Hello "), (2.0, 3.25, " world "), (3.3, 4.0, "  ")),
        language="en",
        duration=4.0,
    )
    transcriber = FasterWhisperTranscriber(
        _artifacts(tmp_path, whisper=_snapshot(tmp_path / "snap"))
    )
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"RIFF")

    result = transcriber.transcribe(audio, language=None)

    assert result.language == "en"
    assert result.duration_s == 4.0
    assert [(segment.start_s, segment.end_s, segment.text) for segment in result.segments] == [
        (0.5, 1.5, "Hello"),
        (2.0, 3.25, "world"),
    ]


@pytest.mark.parametrize(
    ("device", "compute_type"),
    [
        ("cpu", "int8"),
        # "auto" may land on a CPU-only worker: never pick float16 blindly.
        ("auto", "int8"),
        ("cuda", "float16"),
        ("cuda:1", "float16"),
    ],
)
def test_faster_whisper_compute_type_follows_the_device(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    device: str,
    compute_type: str,
) -> None:
    install_faster_whisper(monkeypatch)

    transcriber = FasterWhisperTranscriber(
        _artifacts(tmp_path, whisper=_snapshot(tmp_path / "snap")), device=device
    )

    assert transcriber.compute_type == compute_type


def test_faster_whisper_keeps_an_explicit_language(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = install_faster_whisper(monkeypatch, language="en")
    transcriber = FasterWhisperTranscriber(
        _artifacts(tmp_path, whisper=_snapshot(tmp_path / "snap"))
    )

    result = transcriber.transcribe(tmp_path / "audio.wav", language="he")

    assert result.language == "he"
    assert seen["transcribe"][0][1]["language"] == "he"


def test_faster_whisper_load_failure_redacts_the_model_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    snapshot = _snapshot(tmp_path / "models" / "snap")
    install_faster_whisper(
        monkeypatch, load_error=RuntimeError(f"cannot open {snapshot / 'model.bin'}")
    )

    with pytest.raises(AsrBackendError, match="could not load") as excinfo:
        FasterWhisperTranscriber(_artifacts(tmp_path, whisper=snapshot))

    assert str(snapshot) not in str(excinfo.value)
    assert "<path>" in str(excinfo.value)


def test_faster_whisper_transcribe_failure_redacts_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    snapshot = _snapshot(tmp_path / "models" / "snap")
    install_faster_whisper(
        monkeypatch, transcribe_error=RuntimeError(f"decode failed for {tmp_path}/a.wav")
    )
    transcriber = FasterWhisperTranscriber(_artifacts(tmp_path, whisper=snapshot))
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"RIFF")

    with pytest.raises(AsrBackendError, match="could not transcribe") as excinfo:
        transcriber.transcribe(audio, language="he")

    assert str(tmp_path) not in str(excinfo.value)


def test_faster_whisper_without_the_extra_is_a_clear_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # ``None`` in sys.modules makes ``import faster_whisper`` raise ImportError.
    monkeypatch.setitem(sys.modules, "faster_whisper", None)

    with pytest.raises(AsrBackendError, match="asr extra"):
        FasterWhisperTranscriber(
            _artifacts(tmp_path, whisper=_snapshot(tmp_path / "snap"))
        )


# ------------------------------------------------------------------ sherpa


def write_wav(
    path: Path, *, seconds: float = 2.0, rate: int = 16_000, silence_s: float = 0.0
) -> Path:
    time = np.arange(int(seconds * rate)) / rate
    samples = (0.5 * np.sin(2 * np.pi * 220 * time)).astype(np.float32)
    if silence_s:
        samples = np.concatenate(
            [samples, np.zeros(int(silence_s * rate), dtype=np.float32)]
        )
    pcm = np.clip(samples * 32767, -32768, 32767).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(pcm.tobytes())
    return path


def install_sherpa(
    monkeypatch: pytest.MonkeyPatch,
    *,
    texts: tuple[str, ...] | None = None,
    load_error: Exception | None = None,
    decode_error: Exception | None = None,
) -> dict[str, list[Any]]:
    seen: dict[str, list[Any]] = {"whisper": [], "streams": []}

    class FakeStream:
        def __init__(self) -> None:
            self.result: Any = None

        def accept_waveform(self, rate: int, samples: np.ndarray) -> None:
            seen["streams"].append((rate, int(np.asarray(samples).size)))

    class FakeRecognizer:
        def create_stream(self) -> FakeStream:
            return FakeStream()

        def decode_streams(self, streams: list[FakeStream]) -> None:
            if decode_error is not None:
                raise decode_error
            for index, stream in enumerate(streams):
                text = texts[index] if texts is not None and index < len(texts) else ""
                stream.result = SimpleNamespace(text=text)

    class FakeOfflineRecognizer:
        @staticmethod
        def from_whisper(**kwargs: Any) -> FakeRecognizer:
            if load_error is not None:
                raise load_error
            seen["whisper"].append(kwargs)
            return FakeRecognizer()

    module = types.ModuleType("sherpa_onnx")
    module.OfflineRecognizer = FakeOfflineRecognizer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sherpa_onnx", module)
    return seen


def sherpa_artifacts(tmp_path: Path) -> AsrArtifacts:
    for name in ("small-encoder.int8.onnx", "small-decoder.int8.onnx", "small-tokens.txt"):
        (tmp_path / name).write_bytes(b"stub")
    return _artifacts(tmp_path)


def test_sherpa_requires_a_language(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    install_sherpa(monkeypatch)
    transcriber = SherpaWhisperTranscriber(sherpa_artifacts(tmp_path))

    with pytest.raises(AsrBackendError, match="DOSSIER_ASR_LANGUAGE"):
        transcriber.transcribe(write_wav(tmp_path / "a.wav"), language=None)


def test_sherpa_decodes_vad_chunks_with_timestamps(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = install_sherpa(monkeypatch, texts=("שלום",))
    audio = write_wav(tmp_path / "a.wav", seconds=2.0)
    transcriber = SherpaWhisperTranscriber(sherpa_artifacts(tmp_path))

    result = transcriber.transcribe(audio, language="he")

    assert seen["whisper"][0]["language"] == "he"
    assert result.language == "he"
    assert result.duration_s == pytest.approx(2.0)
    assert len(result.segments) == 1
    segment = result.segments[0]
    assert segment.text == "שלום"
    assert 0.0 <= segment.start_s < segment.end_s <= 2.0
    # One stream per speech run, fed at the WAV's own rate.
    assert seen["streams"] and all(rate == 16_000 for rate, _ in seen["streams"])


def test_sherpa_reuses_the_recognizer_per_language(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = install_sherpa(monkeypatch, texts=("a",))
    audio = write_wav(tmp_path / "a.wav", seconds=1.0)
    transcriber = SherpaWhisperTranscriber(sherpa_artifacts(tmp_path))

    transcriber.transcribe(audio, language="he")
    transcriber.transcribe(audio, language="he")
    transcriber.transcribe(audio, language="en")

    assert [kwargs["language"] for kwargs in seen["whisper"]] == ["he", "en"]


def test_sherpa_load_failure_redacts_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    artifacts = sherpa_artifacts(tmp_path)
    install_sherpa(monkeypatch, load_error=RuntimeError(f"bad model {artifacts.sherpa_encoder}"))
    transcriber = SherpaWhisperTranscriber(artifacts)

    with pytest.raises(AsrBackendError, match="could not load") as excinfo:
        transcriber.transcribe(write_wav(tmp_path / "a.wav"), language="he")

    assert str(tmp_path) not in str(excinfo.value)


def test_sherpa_decode_failure_redacts_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    install_sherpa(monkeypatch, decode_error=RuntimeError(f"cannot read {tmp_path}/a.wav"))
    audio = write_wav(tmp_path / "a.wav")
    transcriber = SherpaWhisperTranscriber(sherpa_artifacts(tmp_path))

    with pytest.raises(AsrBackendError, match="could not transcribe") as excinfo:
        transcriber.transcribe(audio, language="he")

    assert str(tmp_path) not in str(excinfo.value)


def test_speech_chunks_split_a_long_run_under_the_window() -> None:
    rate = 16_000
    time = np.arange(int(70 * rate)) / rate
    samples = (0.5 * np.sin(2 * np.pi * 220 * time)).astype(np.float32)

    chunks = speech_chunks(samples, sample_rate=rate)

    assert len(chunks) >= 3
    assert all(end - start <= MAX_CHUNK_S for start, end in chunks)
    assert chunks[0][0] == pytest.approx(0.0, abs=0.05)
    assert chunks[-1][1] == pytest.approx(70.0, abs=0.1)
    for (_, end), (start, _) in zip(chunks, chunks[1:], strict=False):
        assert end == pytest.approx(start)


# ------------------------------------------------------------------ audio extraction


def test_extract_wav_writes_mono_16k_pcm(tmp_path: Path) -> None:
    require_ffmpeg()
    source = make_video(tmp_path / "clip.mp4", audio=True, duration=1.0)

    target = extract_wav(source, tmp_path / "out.wav")

    rate, samples = read_pcm16_wav(target)
    assert rate == 16_000
    assert samples.size == pytest.approx(16_000, rel=0.05)


def _dominant_hz(rate: int, samples: np.ndarray) -> float:
    spectrum = np.abs(np.fft.rfft(samples))
    frequencies = np.fft.rfftfreq(samples.size, 1 / rate)
    return float(frequencies[int(np.argmax(spectrum))])


def test_extract_wav_selects_the_requested_audio_stream(tmp_path: Path) -> None:
    require_ffmpeg()
    from tests.media_fixtures import make_multitrack_video

    # Speaker tracks are 300 Hz and 340 Hz: absolute stream 2 is the second one.
    source = make_multitrack_video(tmp_path / "multi.mp4", speakers=("A", "B"))

    first = read_pcm16_wav(extract_wav(source, tmp_path / "first.wav", stream_index=1))
    second = read_pcm16_wav(extract_wav(source, tmp_path / "second.wav", stream_index=2))

    assert _dominant_hz(*first) == pytest.approx(300, abs=5)
    assert _dominant_hz(*second) == pytest.approx(340, abs=5)


def test_extract_wav_failure_leaves_no_file(tmp_path: Path) -> None:
    require_ffmpeg()
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not media")
    target = tmp_path / "out.wav"

    from app.media.probe import MediaError

    with pytest.raises(MediaError):
        extract_wav(bad, target)
    assert not target.exists()


@pytest.mark.parametrize("method", ["wav", "flac", "flacs"])
def test_a_timed_out_extraction_leaves_no_partial_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    from app.media import audio as audio_module
    from app.media.probe import MediaError

    source = tmp_path / "in.mp4"
    source.write_bytes(b"media")

    def timing_out(argv: list[str], *, timeout_s: float, action: str) -> Any:
        # Every caller passes its output path last; write a partial file there.
        Path(argv[-1]).write_bytes(b"partial")
        raise MediaError(f"ffmpeg timed out {action}")

    monkeypatch.setattr(audio_module, "_run_ffmpeg", timing_out)
    target = tmp_path / "out.wav" if method == "wav" else tmp_path / "cache" / "out.flac"

    with pytest.raises(MediaError, match="timed out"):
        if method == "wav":
            extract_wav(source, target)
        elif method == "flac":
            extract_audio_stream(source, target, stream_index=0)
        else:
            extract_audio_streams(source, {0: target})

    assert not target.exists()
    leftovers = [
        path for path in tmp_path.rglob("*") if path.is_file() and path != source
    ]
    assert leftovers == []


def test_read_pcm16_wav_rejects_non_pcm(tmp_path: Path) -> None:
    path = tmp_path / "garbage.wav"
    path.write_bytes(b"this is not a wav file")

    with pytest.raises(ValueError):
        read_pcm16_wav(path)


# ------------------------------------------------------------------ real model (opt-in)

REAL_MODEL_PATH = os.environ.get("DOSSIER_ASR_MODEL_PATH")
requires_real_model = pytest.mark.skipif(
    not REAL_MODEL_PATH or importlib.util.find_spec("faster_whisper") is None,
    reason=(
        "set DOSSIER_ASR_MODEL_PATH to a fetched faster-whisper snapshot and "
        "install the asr extra (`uv sync --extra asr`)"
    ),
)


def _flite_available() -> bool:
    try:
        completed = subprocess.run(
            ["ffmpeg", "-hide_banner", "-filters"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return False
    return "flite" in completed.stdout


def _unused_sherpa(tmp_path: Path) -> dict[str, Path]:
    return {
        "sherpa_encoder": tmp_path / "unused-encoder.onnx",
        "sherpa_decoder": tmp_path / "unused-decoder.onnx",
        "sherpa_tokens": tmp_path / "unused-tokens.txt",
    }


@requires_real_model
def test_real_model_transcribes_english_speech(tmp_path: Path) -> None:
    if not _flite_available():
        pytest.skip("ffmpeg has no flite TTS filter to build an English fixture")
    wav = tmp_path / "english.wav"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "flite=text='Hello, this is a caption test.':voice=slt",
            "-ar",
            "16000",
            "-ac",
            "1",
            str(wav),
        ],
        check=True,
        capture_output=True,
    )
    transcriber = FasterWhisperTranscriber(
        AsrArtifacts(whisper=Path(REAL_MODEL_PATH or ""), **_unused_sherpa(tmp_path))
    )

    result = transcriber.transcribe(wav, language="en")

    assert result.language == "en"
    assert result.duration_s > 0
    assert result.segments
    assert all(
        0 <= segment.start_s <= segment.end_s <= result.duration_s + 1
        for segment in result.segments
    )
    cues = build_cues(result.segments, max_chars=42, cps=15, duration_s=result.duration_s)
    assert cues and parse_srt(format_srt(cues))


@requires_real_model
def test_real_model_transcribes_a_hebrew_fixture(tmp_path: Path) -> None:
    fixture = os.environ.get("DOSSIER_ASR_HEBREW_FIXTURE")
    if not fixture or not Path(fixture).is_file():
        pytest.skip(
            "set DOSSIER_ASR_HEBREW_FIXTURE to a short Hebrew recording to run this"
        )
    model = os.environ.get("DOSSIER_ASR_HEBREW_MODEL_PATH") or REAL_MODEL_PATH
    transcriber = FasterWhisperTranscriber(
        AsrArtifacts(whisper=Path(model or ""), **_unused_sherpa(tmp_path))
    )

    result = transcriber.transcribe(Path(fixture), language="he")

    assert result.language == "he"
    assert result.segments
    cues = build_cues(result.segments, max_chars=42, cps=15, duration_s=result.duration_s)
    assert cues and parse_srt(format_srt(cues))



