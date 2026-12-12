"""Helpers that build tiny real media files with ffmpeg.

Skipping is explicit: a machine without ffmpeg still runs the rest of the suite,
but every test that needs a probe says why it was skipped.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen


def make_font(
    path: Path, *, family: str = "Dossier Test", style: str = "Regular"
) -> Path:
    """A tiny real TrueType font with a family/style/version name table."""

    builder = FontBuilder(1000, isTTF=True)
    builder.setupGlyphOrder([".notdef", "A"])
    builder.setupCharacterMap({65: "A"})
    glyphs = {}
    for name in (".notdef", "A"):
        pen = TTGlyphPen(None)
        if name == "A":
            pen.moveTo((0, 0))
            pen.lineTo((0, 700))
            pen.lineTo((500, 700))
            pen.lineTo((500, 0))
            pen.closePath()
        glyphs[name] = pen.glyph()
    builder.setupGlyf(glyphs)
    builder.setupHorizontalMetrics({".notdef": (500, 0), "A": (500, 0)})
    builder.setupHorizontalHeader(ascent=800, descent=-200)
    builder.setupNameTable({"familyName": family, "styleName": style})
    builder.font["name"].setName("Version 1.0", 5, 3, 1, 0x409)
    builder.setupOS2()
    builder.setupPost()
    path.parent.mkdir(parents=True, exist_ok=True)
    builder.save(path)
    return path


def require_ffmpeg() -> None:
    # Fixtures are built with the ffmpeg binary; probing itself (PyAV) needs
    # no external binary.
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is required for media tests")


def make_video(
    path: Path,
    *,
    audio: bool = False,
    duration: float = 1.0,
    size: tuple[int, int] = (160, 120),
    fps: int = 10,
) -> Path:
    require_ffmpeg()
    path.parent.mkdir(parents=True, exist_ok=True)
    width, height = size
    argv = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc=size={width}x{height}:rate={fps}:duration={duration}",
    ]
    if audio:
        argv += [
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:duration={duration}",
        ]
    argv += ["-c:v", "libx264", "-pix_fmt", "yuv420p"]
    if audio:
        argv += ["-c:a", "aac", "-shortest"]
    argv.append(str(path))
    subprocess.run(argv, check=True, capture_output=True)
    return path


def make_multitrack_video(
    path: Path,
    *,
    speakers: tuple[str, ...] = ("Alice", "Bob"),
    duration: float = 1.0,
) -> Path:
    """A video with one video stream and one named mono audio stream per speaker."""

    require_ffmpeg()
    path.parent.mkdir(parents=True, exist_ok=True)
    argv = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc=size=160x120:rate=10:duration={duration}",
    ]
    for index in range(len(speakers)):
        argv += [
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={300 + index * 40}:duration={duration}",
        ]
    argv += ["-map", "0:v"]
    for index in range(len(speakers)):
        argv += [
            "-map",
            f"{index + 1}:a",
            f"-metadata:s:a:{index}",
            f"handler_name={speakers[index]}",
        ]
    argv += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)]
    subprocess.run(argv, check=True, capture_output=True)
    return path


def make_mixed_multitrack_video(
    path: Path,
    *,
    speakers: tuple[str, ...] = ("Illor", "Vered"),
    duration: float = 1.0,
) -> Path:
    """A video with a stereo program mix followed by one titled mono mic per speaker.

    The mix is the first audio stream, so it carries ffmpeg's automatic
    ``default`` disposition; the speaker tracks do not.
    """

    require_ffmpeg()
    path.parent.mkdir(parents=True, exist_ok=True)
    argv = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc=size=160x120:rate=10:duration={duration}",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=220:duration={duration}",
    ]
    for index in range(len(speakers)):
        argv += [
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={300 + index * 40}:duration={duration}",
        ]
    argv += [
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-ac:a:0",
        "2",
        "-metadata:s:a:0",
        "handler_name=Program Mix",
    ]
    for index in range(len(speakers)):
        argv += [
            "-map",
            f"{index + 2}:a",
            f"-metadata:s:a:{index + 1}",
            f"handler_name={speakers[index]}",
        ]
    argv += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)]
    subprocess.run(argv, check=True, capture_output=True)
    return path


def make_sum_mix_multitrack_video(
    path: Path,
    *,
    speakers: tuple[str, ...] = ("Alice", "Bob", "Carol"),
    duration: float = 40.0,
) -> Path:
    """Video + a program mix that is the exact sum of one mono track per speaker.

    This is the layout the content classifier is meant to recognise: the mix is
    derived from the isolated tracks, so it reconstructs them at R²≈1.
    """

    require_ffmpeg()
    path.parent.mkdir(parents=True, exist_ok=True)
    argv = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc=size=160x120:rate=10:duration={duration}",
    ]
    for index in range(len(speakers)):
        argv += [
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={220 + index * 120}:duration={duration}",
        ]
    labels = "".join(f"[{index + 1}:a]" for index in range(len(speakers)))
    argv += [
        "-filter_complex",
        f"{labels}amix=inputs={len(speakers)}:normalize=0[mix]",
        "-map",
        "0:v",
        "-map",
        "[mix]",
    ]
    for index in range(len(speakers)):
        argv += ["-map", f"{index + 1}:a"]
    argv += ["-metadata:s:a:0", "handler_name=Program Mix"]
    for index, speaker in enumerate(speakers):
        argv += [f"-metadata:s:a:{index + 1}", f"handler_name={speaker}"]
    argv += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "pcm_s24le", str(path)]
    subprocess.run(argv, check=True, capture_output=True)
    return path


def make_image(path: Path, *, size: tuple[int, int] = (160, 120)) -> Path:
    """One still frame as a real image file."""
    require_ffmpeg()
    path.parent.mkdir(parents=True, exist_ok=True)
    width, height = size
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=size={width}x{height}:rate=1:duration=1",
            "-frames:v",
            "1",
            str(path),
        ],
        check=True,
        capture_output=True,
    )
    return path


def make_audio(path: Path, *, frequency: int = 330) -> Path:
    require_ffmpeg()
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={frequency}:duration=1",
            "-c:a",
            "pcm_s16le",
            str(path),
        ],
        check=True,
        capture_output=True,
    )
    return path


def make_bundle(
    root: Path,
    *,
    spec: bool = False,
    angles: int = 2,
    mics: int = 2,
) -> Path:
    """A two-angle, two-microphone bundle under ``root``."""

    angle_dir = root / "angles"
    audio_dir = root / ("audio" if spec else "mics")
    for index in range(angles):
        # Vary the frame size: two byte-identical angles would collapse under the
        # (episode, kind, sha256) unique index, and real cameras never match.
        make_video(angle_dir / f"cam{index}.mp4", size=(160 + index * 16, 120))
    for index in range(mics):
        make_audio(audio_dir / f"mic{index}.wav", frequency=330 + index * 20)

    if spec:
        lines = [
            'kind = "bundle"',
            'language = "he"',
            'title = "Episode 12"',
        ]
        for index in range(angles):
            role = "program" if index == 0 else "angle"
            lines += [
                "",
                "[[angles]]",
                f'key = "cam{index}"',
                f'path = "angles/cam{index}.mp4"',
                f'role = "{role}"',
            ]
        for index in range(mics):
            lines += [
                "",
                "[[audio]]",
                f'speaker = "speaker{index}"',
                f'path = "audio/mic{index}.wav"',
                "gain_db = 0.0",
            ]
        (root / "episode.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return root
