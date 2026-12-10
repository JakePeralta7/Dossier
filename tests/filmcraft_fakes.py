"""A FilmCraft runner double shared by the edit build/finish tests.

The fake is a Python object, never a shell: it records every script, allocates
item and clip ids the way the CLI does, writes a canned v19 project on
``file.saveAs`` and writes a real one-pixel PNG for every QC ``render``.
"""

from __future__ import annotations

import json
import struct
import zlib
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from app.edit.errors import FilmCraftCommandError
from app.edit.runner import FilmCraftResult


def png_bytes(width: int = 640, height: int = 360) -> bytes:
    """A tiny but structurally valid RGB PNG for the still validator."""

    def chunk(kind: bytes, payload: bytes) -> bytes:
        return (
            struct.pack(">I", len(payload))
            + kind
            + payload
            + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
        )

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    row = b"\x00" + b"\x00\x00\x00" * width
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(row * height))
        + chunk(b"IEND", b"")
    )


class FakeRunner:
    """A FilmCraft runner that records scripts and saves a canned project."""

    def __init__(
        self,
        *,
        project: Mapping[str, Any] | None = None,
        fail_on: tuple[int, int] | None = None,
        save: bool = True,
        save_scripts: set[int] | None = None,
        version: str = "0.21.1",
        render_exit_code: int = 0,
        render_empty_at: float | None = None,
        export_bytes: bytes = b"fake-export",
        export_offline: bool = False,
    ) -> None:
        self.project: dict[str, Any] = dict(
            project
            if project is not None
            else {"format": "filmcraft.project", "schema_version": 19, "project": {}}
        )
        # (script index, 1-based line number) that raises like a failing CLI line.
        self.fail_on = fail_on
        self.save = save
        # When set, only these script indexes write their file.saveAs target.
        self.save_scripts = save_scripts
        self.version_text = version
        self.render_exit_code = render_exit_code
        # The render at this second writes an empty file (a failed still).
        self.render_empty_at = render_empty_at
        # What a file.exportMedia writes (or that its media went offline).
        self.export_bytes = export_bytes
        self.export_offline = export_offline
        self.scripts: list[list[dict[str, Any]]] = []
        self.saved: list[Path] = []
        self.renders: list[list[str]] = []
        self._item = 0
        self._clip = 0

    async def version(self) -> str:
        return self.version_text

    async def run_script(
        self,
        commands: Iterable[Mapping[str, Any]],
        *,
        timeout_s: float,
        log_path: Path | None = None,
    ) -> list[dict[str, Any]]:
        script = [dict(command) for command in commands]
        index = len(self.scripts)
        self.scripts.append(script)
        results: list[dict[str, Any]] = []
        for number, command in enumerate(script, start=1):
            if self.fail_on == (index, number):
                raise FilmCraftCommandError(
                    f"filmcraft command {number} ({command['id']}) failed",
                    line=number,
                    exit_code=1,
                    stderr_tail="fake failure",
                )
            result: dict[str, Any] = {}
            if command["id"] == "file.import":
                self._item += 1
                result = {"errors": [], "items": [self._item]}
            elif command["id"] == "file.newSequence":
                result = {"sequence": 90}
            elif command["id"] == "timeline.place":
                self._clip += 1
                result = {"clips": [self._clip]}
            elif command["id"] == "captions.import":
                result = {"track": 91, "captions": 1, "format": "SubRip (SRT)"}
            elif command["id"] == "file.exportMedia":
                if self.export_offline:
                    result = {
                        "job": 1,
                        "path": command["params"]["path"],
                        "offlineMedia": ["missing.mp4"],
                        "result": {},
                        "warnings": [],
                    }
                else:
                    path = Path(command["params"]["path"])
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(self.export_bytes)
                    result = {
                        "job": 1,
                        "path": str(path),
                        "offlineMedia": [],
                        "result": {
                            "bytes": len(self.export_bytes),
                            "frames": 0,
                            "path": str(path),
                        },
                        "warnings": [],
                    }
            elif (
                command["id"] == "file.saveAs"
                and self.save
                and (self.save_scripts is None or index in self.save_scripts)
            ):
                path = Path(command["params"]["path"])
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(self.project), encoding="utf-8")
                self.saved.append(path)
            results.append({"id": command["id"], "line": number, "ok": True, "result": result})
        return results

    async def run(
        self,
        args: Iterable[str],
        *,
        timeout_s: float,
        log_path: Path | None = None,
    ) -> FilmCraftResult:
        argv = [str(arg) for arg in args]
        self.renders.append(argv)
        target = Path(argv[argv.index("--out") + 1])
        seconds = float(argv[argv.index("--seconds") + 1])
        target.parent.mkdir(parents=True, exist_ok=True)
        if self.render_exit_code != 0:
            return FilmCraftResult(
                exit_code=self.render_exit_code,
                stdout="",
                stderr="render failed",
                lines=[],
            )
        if self.render_empty_at is not None and abs(seconds - self.render_empty_at) < 0.0005:
            target.write_bytes(b"")
        else:
            target.write_bytes(png_bytes())
        return FilmCraftResult(exit_code=0, stdout="", stderr="", lines=[])


__all__ = ["FakeRunner", "png_bytes"]
