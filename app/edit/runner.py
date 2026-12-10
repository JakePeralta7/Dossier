"""Headless FilmCraft CLI runner.

The CLI is always invoked as an argv list through :class:`subprocess.Popen`
(never a shell string), in its own process group so a timeout or a cancelled
arq job can stop the whole tree. Reader threads drain stdout and stderr, so a
chatty child cannot deadlock on a full pipe, and the asynchronous surface only
polls the child and joins the drain.

Nothing here knows about projects, manifests or jobs: it is the reusable
process layer for the FilmCraft tasks.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import signal
import subprocess
import sys
import threading
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

from app.edit.errors import (
    FilmCraftCommandError,
    FilmCraftError,
    FilmCraftTimeout,
    FilmCraftVersionError,
)

# ``--version`` answers at once; the bound only protects against a hung binary.
_VERSION_TIMEOUT_S = 30.0
_POLL_INTERVAL_S = 0.05
# Grace between SIGTERM/terminate and SIGKILL/taskkill.
_KILL_GRACE_S = 5.0
# Reader threads reach EOF as soon as the tree is gone; this bound only guards
# against a descendant that escaped the group and still holds the pipe.
_DRAIN_TIMEOUT_S = 10.0
_STDERR_TAIL_CHARS = 2000
_READ_CHUNK = 65536
_VERSION_RE = re.compile(
    r"^filmcraft-cli\s+v?(\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)?)$"
)

logger = logging.getLogger("dossier.edit")

_IS_WINDOWS = sys.platform == "win32"
# POSIX-only names fetched dynamically: the Windows stubs omit them, and a
# platform-gated ``# type: ignore`` would be unused (and thus an error) when
# mypy runs on Linux. The Windows branch below never reaches these.
_KILLPG = getattr(os, "killpg", None)
_SIGKILL = getattr(signal, "SIGKILL", signal.SIGTERM)


@dataclass(slots=True)
class FilmCraftResult:
    """One finished CLI invocation."""

    exit_code: int
    stdout: str
    stderr: str
    lines: list[dict[str, Any]]


def exec_args(command: str, params: Mapping[str, Any] | None = None) -> list[str]:
    """argv for one headless command (``exec <id> [json params]``)."""

    args = ["exec", command]
    if params is not None:
        args.append(json.dumps(dict(params), ensure_ascii=False))
    return args


def _drain(stream: IO[bytes] | None, chunks: list[bytes]) -> None:
    """Read a pipe to EOF into ``chunks`` so the child never blocks on it."""

    if stream is None:
        return
    try:
        while True:
            chunk = stream.read(_READ_CHUNK)
            if not chunk:
                break
            chunks.append(chunk)
    except (OSError, ValueError):  # the pipe was closed under us
        pass
    finally:
        with contextlib.suppress(OSError, ValueError):
            stream.close()


def _feed(stream: IO[bytes] | None, text: str) -> None:
    """Write stdin off the event loop, then close it (EOF for the child)."""

    if stream is None:
        return
    try:
        stream.write(text.encode("utf-8"))
        stream.flush()
    except (BrokenPipeError, OSError, ValueError):
        pass
    finally:
        with contextlib.suppress(BrokenPipeError, OSError):
            stream.close()


def _decode(chunks: Sequence[bytes]) -> str:
    text = b"".join(chunks).decode("utf-8", errors="replace")
    return text.removeprefix("\ufeff")


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _json_objects(text: str) -> list[dict[str, Any]]:
    """Every stdout line that is a JSON object; other lines stay in ``stdout``."""

    objects: list[dict[str, Any]] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            objects.append(value)
    return objects


def _stderr_tail(stderr: str) -> str:
    return stderr.strip()[-_STDERR_TAIL_CHARS:]


def _describe(args: Sequence[str]) -> str:
    text = " ".join(str(arg) for arg in args)
    return text if len(text) <= 200 else text[:197] + "..."


def _append_log(path: Path | None, stdout: str, stderr: str) -> None:
    """Append both streams to ``path`` (parents created, newlines normalized).

    A log write is diagnostic: an unwritable path must not mask the CLI's
    result, nor the timeout/cancellation that is already propagating.
    """

    if path is None:
        return
    # A newline between the streams: stdout without a trailing newline must not
    # glue itself to the first stderr line ("out" + "err" -> "out\nerr").
    out_text = _normalize_newlines(stdout)
    if out_text and not out_text.endswith("\n"):
        out_text += "\n"
    text = out_text + _normalize_newlines(stderr)
    if text and not text.endswith("\n"):
        text += "\n"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
    except OSError:
        logger.warning("cannot append FilmCraft output to %s", path, exc_info=True)


class FilmCraftRunner:
    """Run the FilmCraft CLI as a cancellable, bounded subprocess."""

    def __init__(
        self, binary: Path | str, *, env: Mapping[str, str] | None = None
    ) -> None:
        self.binary = Path(binary)
        self.env = None if env is None else dict(env)

    def _environment(self) -> dict[str, str] | None:
        if self.env is None:
            return None
        merged = dict(os.environ)
        merged.update(self.env)
        return merged

    def _spawn(
        self, args: Sequence[str], stdin_text: str | None
    ) -> subprocess.Popen[bytes]:
        argv = [str(self.binary), *args]
        try:
            return subprocess.Popen(
                argv,
                stdin=(
                    subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL
                ),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=not _IS_WINDOWS,
                creationflags=(
                    subprocess.CREATE_NEW_PROCESS_GROUP if _IS_WINDOWS else 0
                ),
                env=self._environment(),
            )
        except OSError as exc:
            raise FilmCraftError(
                f"cannot start FilmCraft CLI {self.binary}: {exc}"
            ) from exc

    def _kill(self, process: subprocess.Popen[bytes]) -> None:
        """Stop the whole tree, even when the direct child already exited.

        The CLI may have spawned helpers (ffmpeg); the group/tree outlives the
        leader. Windows ``taskkill /T`` walks the live parent/child tree, so it
        must run before anything orphans the grandchildren; POSIX signals the
        process group, whose id stays valid while any member lives.
        """

        if _IS_WINDOWS:
            # A nonzero taskkill (already gone, access denied) is not fatal:
            # the bounded waits below decide what is left.
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                capture_output=True,
                check=False,
            )
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(timeout=_KILL_GRACE_S)
            if process.poll() is None:  # pragma: no cover - taskkill failed
                with contextlib.suppress(OSError):
                    process.terminate()
        else:
            if _KILLPG is not None:
                with contextlib.suppress(ProcessLookupError):
                    _KILLPG(process.pid, signal.SIGTERM)
            else:  # pragma: no cover - every POSIX platform has killpg
                process.terminate()
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(timeout=_KILL_GRACE_S)
            # Unconditional: the leader may be gone while a grandchild lives.
            if _KILLPG is not None:
                with contextlib.suppress(ProcessLookupError):
                    _KILLPG(process.pid, _SIGKILL)
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.wait(timeout=_KILL_GRACE_S)

    def _finish(
        self,
        process: subprocess.Popen[bytes],
        readers: Sequence[threading.Thread],
        out_chunks: list[bytes],
        err_chunks: list[bytes],
        log_path: Path | None,
    ) -> tuple[int, str, str]:
        """Reap, join the drains, decode and log. Safe to call after a kill."""

        try:
            exit_code = process.wait(timeout=_KILL_GRACE_S)
        except subprocess.TimeoutExpired:  # pragma: no cover - kill already waited
            exit_code = process.returncode if process.returncode is not None else -1
        for thread in readers:
            thread.join(timeout=_DRAIN_TIMEOUT_S)
        stdout = _decode(out_chunks)
        stderr = _decode(err_chunks)
        _append_log(log_path, stdout, stderr)
        return exit_code, stdout, stderr

    def _reap(
        self,
        process: subprocess.Popen[bytes],
        readers: Sequence[threading.Thread],
        out_chunks: list[bytes],
        err_chunks: list[bytes],
        log_path: Path | None,
    ) -> None:
        self._kill(process)
        self._finish(process, readers, out_chunks, err_chunks, log_path)

    async def run(
        self,
        args: Sequence[str],
        *,
        timeout_s: float,
        log_path: Path | None = None,
        stdin_text: str | None = None,
    ) -> FilmCraftResult:
        """Run one CLI invocation and capture its streams.

        Raises :class:`FilmCraftTimeout` when the deadline passes and
        :class:`FilmCraftError` when the binary cannot start; a nonzero exit is
        returned in the result, not raised. Cancelling the awaiting task kills
        the child before ``CancelledError`` propagates.
        """

        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        process = self._spawn(args, stdin_text)
        out_chunks: list[bytes] = []
        err_chunks: list[bytes] = []
        readers = [
            threading.Thread(
                target=_drain, args=(process.stdout, out_chunks), daemon=True
            ),
            threading.Thread(
                target=_drain, args=(process.stderr, err_chunks), daemon=True
            ),
        ]
        for thread in readers:
            thread.start()
        if stdin_text is not None:
            threading.Thread(
                target=_feed, args=(process.stdin, stdin_text), daemon=True
            ).start()

        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_s
        try:
            while process.poll() is None:
                if loop.time() >= deadline:
                    await loop.run_in_executor(
                        None,
                        self._reap,
                        process,
                        readers,
                        out_chunks,
                        err_chunks,
                        log_path,
                    )
                    raise FilmCraftTimeout(
                        f"FilmCraft CLI did not finish within {timeout_s:g}s: "
                        f"{_describe(args)}"
                    )
                await asyncio.sleep(_POLL_INTERVAL_S)
        except asyncio.CancelledError:
            # Cleanup must not be cancelled again: shield it, then propagate.
            await asyncio.shield(
                loop.run_in_executor(
                    None,
                    self._reap,
                    process,
                    readers,
                    out_chunks,
                    err_chunks,
                    log_path,
                )
            )
            raise

        exit_code, stdout, stderr = self._finish(
            process, readers, out_chunks, err_chunks, log_path
        )
        return FilmCraftResult(
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            lines=_json_objects(stdout),
        )

    async def version(self) -> str:
        """The CLI's semantic version, parsed from ``filmcraft-cli <semver>``."""

        try:
            result = await self.run(["--version"], timeout_s=_VERSION_TIMEOUT_S)
        except FilmCraftError as exc:
            raise FilmCraftVersionError(
                f"cannot run FilmCraft CLI {self.binary} --version: {exc}"
            ) from exc
        if result.exit_code != 0:
            raise FilmCraftVersionError(
                f"FilmCraft CLI --version exited {result.exit_code}: "
                f"{result.stderr.strip()[:500]}"
            )
        for line in result.stdout.splitlines():
            match = _VERSION_RE.match(line.strip())
            if match:
                return match.group(1)
        raise FilmCraftVersionError(
            "cannot parse the FilmCraft CLI version from "
            f"{result.stdout.strip()!r}"
        )

    async def ensure_version(self, expected: str) -> None:
        """Fail unless the CLI reports exactly ``expected``."""

        found = await self.version()
        wanted = expected.strip().removeprefix("v")
        if found != wanted:
            raise FilmCraftVersionError(
                f"FilmCraft CLI {found} does not match the expected {wanted}"
            )

    async def run_script(
        self,
        commands: Iterable[Mapping[str, Any]],
        *,
        timeout_s: float,
        log_path: Path | None = None,
    ) -> list[dict[str, Any]]:
        """Run a JSONL script (``run -``) and return each command's result.

        Every stdout line must be a JSON object. A nonzero exit raises
        :class:`FilmCraftCommandError` naming the first command without a
        result and the stderr tail.
        """

        script_commands = [dict(command) for command in commands]
        script = "".join(
            json.dumps(command, ensure_ascii=False) + "\n"
            for command in script_commands
        )
        result = await self.run(
            ["run", "-"], timeout_s=timeout_s, log_path=log_path, stdin_text=script
        )

        lines: list[dict[str, Any]] = []
        for number, raw in enumerate(result.stdout.splitlines(), start=1):
            if not raw.strip():
                continue
            try:
                value = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise FilmCraftCommandError(
                    f"filmcraft line {number} is not JSON: {raw[:200]!r}",
                    line=number,
                    exit_code=result.exit_code,
                    stderr_tail=_stderr_tail(result.stderr),
                ) from exc
            if not isinstance(value, dict):
                raise FilmCraftCommandError(
                    f"filmcraft line {number} is not a JSON object: {raw[:200]!r}",
                    line=number,
                    exit_code=result.exit_code,
                    stderr_tail=_stderr_tail(result.stderr),
                )
            lines.append(value)

        if result.exit_code != 0:
            failing = len(lines) + 1
            identifier = (
                script_commands[failing - 1].get("id")
                if failing <= len(script_commands)
                else None
            )
            label = f"filmcraft command {failing}"
            if identifier is not None:
                label += f" ({identifier})"
            raise FilmCraftCommandError(
                f"{label} failed with exit code {result.exit_code}: "
                f"{_stderr_tail(result.stderr)}",
                line=failing,
                exit_code=result.exit_code,
                stderr_tail=_stderr_tail(result.stderr),
            )
        return lines


__all__ = ["FilmCraftResult", "FilmCraftRunner", "exec_args"]
