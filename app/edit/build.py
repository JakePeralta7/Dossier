"""Plan -> FilmCraft command passes -> a validated v19 ``.fcproj``.

The CLI allocates item ids at run time, so one static script cannot import a
file and then place it. The build therefore runs two passes: the import pass
creates the project and imports every used source into an intermediate save,
and the assembly pass reopens that file, creates the sequence, places the cuts
and saves the final project. Item ids are read from the ``file.import`` results
between the passes. Keeping the two saves apart means a stale import-only
project can never be published when the assembly pass exits without writing.

The command hash covers the deterministic passes only. The save/open paths are
local plumbing that changes on every build, so the ``file.saveAs``/``file.open``
commands that carry them are appended to the executed scripts after hashing.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Protocol

import anyio

from app.edit import inputs
from app.edit.commands import Command, Pass, command_hash
from app.edit.errors import FilmCraftCommandError, FilmCraftError
from app.edit.plan import RoughCutPlan

# FilmCraft 0.21.1 reads and writes project schema 19 (see the plan's platform
# facts); a saved project with another schema is never published.
PROJECT_SCHEMA_VERSION = 19

# The build makes two CLI invocations inside the filmcraft_build task's
# 15-minute budget: 2 x 7 min = 14 min, leaving a minute for the probe, the
# plan and the revision store. The runner kills the CLI's whole process tree
# when one invocation expires.
DEFAULT_TIMEOUT_S = 7 * 60.0


class ScriptRunner(Protocol):
    """The runner surface a build needs; :class:`FilmCraftRunner` satisfies it."""

    async def run_script(
        self,
        commands: Iterable[Mapping[str, Any]],
        *,
        timeout_s: float,
        log_path: Path | None = None,
    ) -> list[dict[str, Any]]: ...

    async def version(self) -> str: ...


@dataclass(frozen=True, slots=True)
class MediaImport:
    """One media file the rough cut uses, keyed by its source key."""

    key: str
    # Dataset-relative source path: the only path a manifest may carry.
    path: str
    # Resolved existing file, passed to ``file.import``.
    media_path: Path


@dataclass(frozen=True, slots=True)
class SequenceSettings:
    """The sequence the rough cut is assembled in, taken from the program probe."""

    name: str
    width: int
    height: int
    fps: float
    sample_rate: int


@dataclass(frozen=True, slots=True)
class BuiltProject:
    """The saved project bytes plus what the manifest records about them."""

    content: bytes
    command_hash: str
    filmcraft_version: str
    passes: tuple[Pass, ...]


class RoughCutBuilder:
    """Run a rough-cut plan through the FilmCraft CLI into one staged project."""

    def __init__(
        self,
        runner: ScriptRunner,
        *,
        staging: Path,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        log_path: Path | None = None,
    ) -> None:
        self._runner = runner
        self._staging = Path(staging)
        self._timeout_s = timeout_s
        self._log_path = log_path

    async def build(
        self,
        plan: RoughCutPlan,
        *,
        imports: Sequence[MediaImport],
        audio_key: str,
        sequence: SequenceSettings,
        project_name: str,
    ) -> BuiltProject:
        """Import, assemble and save one rough cut; returns the validated bytes."""

        if not plan.cuts:
            raise FilmCraftError("the rough-cut plan has no cuts")
        version = await self._runner.version()
        # The import pass saves to its own file: the final staging path is only
        # ever written by the assembly pass, so an assembly run that exits 0
        # without saving can never publish the import-only project.
        import_path = self._import_path()

        try:
            import_pass = self._import_pass(imports, project_name)
            results = await self._run(
                Pass(
                    name="import",
                    commands=(
                        *import_pass.commands,
                        self._save_command(import_path),
                    ),
                    input_digest=import_pass.input_digest,
                )
            )
            item_ids = self._item_ids(imports, results[1 : len(imports) + 1])

            assembly_pass = self._assembly_pass(
                plan, item_ids, audio_key=audio_key, sequence=sequence
            )
            command_digest = command_hash((import_pass, assembly_pass))
            await self._run(
                Pass(
                    name="assemble",
                    commands=(
                        Command(
                            id="file.open", params={"path": str(import_path)}
                        ),
                        *assembly_pass.commands,
                        self._save_command(self._staging),
                    ),
                    input_digest=assembly_pass.input_digest,
                )
            )

            content = await anyio.to_thread.run_sync(self._read_staged)
        finally:
            await anyio.to_thread.run_sync(
                partial(import_path.unlink, missing_ok=True)
            )
        return BuiltProject(
            content=content,
            command_hash=command_digest,
            filmcraft_version=version,
            passes=(import_pass, assembly_pass),
        )

    # ------------------------------------------------------------------ passes

    def _import_path(self) -> Path:
        """The import pass's intermediate save, next to the final staging file."""

        return self._staging.with_name(
            f"{self._staging.stem}.import{self._staging.suffix}"
        )

    def _save_command(self, path: Path) -> Command:
        return Command(id="file.saveAs", params={"path": str(path)})

    def _import_pass(self, imports: Sequence[MediaImport], project_name: str) -> Pass:
        commands = [Command(id="file.newProject", params={"name": project_name})]
        commands.extend(
            Command(id="file.import", params={"paths": [str(media.media_path)]})
            for media in imports
        )
        return Pass(
            name="import",
            commands=tuple(commands),
            input_digest=inputs.digest(
                [{"key": media.key, "path": media.path} for media in imports]
            ),
        )

    def _assembly_pass(
        self,
        plan: RoughCutPlan,
        item_ids: Mapping[str, int],
        *,
        audio_key: str,
        sequence: SequenceSettings,
    ) -> Pass:
        commands = [
            Command(
                id="file.newSequence",
                params={
                    "name": sequence.name,
                    "width": sequence.width,
                    "height": sequence.height,
                    "fps": sequence.fps,
                    "sampleRate": sequence.sample_rate,
                    "video": 1,
                    "audio": 1,
                },
            )
        ]
        for cut in plan.cuts:
            common: dict[str, Any] = {
                "seconds": cut.start_seconds,
                "sourceIn": {"seconds": cut.start_s},
                "duration": {"seconds": cut.duration_seconds},
            }
            commands.append(
                Command(
                    id="timeline.place",
                    params={
                        "item": item_ids[cut.angle],
                        "track": "V1",
                        **common,
                        "video": True,
                        "audio": False,
                    },
                )
            )
            if audio_key:
                commands.append(
                    Command(
                        id="timeline.place",
                        params={
                            "item": item_ids[audio_key],
                            "track": "A1",
                            **common,
                            "video": False,
                            "audio": True,
                        },
                    )
                )
        return Pass(
            name="assemble",
            commands=tuple(commands),
            input_digest=plan.digest(),
        )

    # ------------------------------------------------------------------ results

    async def _run(self, pass_obj: Pass) -> list[dict[str, Any]]:
        results = await self._runner.run_script(
            pass_obj.bodies(), timeout_s=self._timeout_s, log_path=self._log_path
        )
        if len(results) != len(pass_obj.commands):
            raise FilmCraftError(
                f"pass {pass_obj.name!r}: expected {len(pass_obj.commands)} "
                f"results, got {len(results)}"
            )
        for command, result in zip(pass_obj.commands, results, strict=True):
            if result.get("ok") is False:
                detail = result.get("error", result.get("result", result))
                raise FilmCraftCommandError(
                    f"filmcraft command {command.id!r} failed: "
                    f"{json.dumps(detail, ensure_ascii=False, default=str)[:500]}"
                )
        return results

    def _item_ids(
        self, imports: Sequence[MediaImport], results: Sequence[Mapping[str, Any]]
    ) -> dict[str, int]:
        """Map every imported source key to the item id the CLI allocated."""

        ids: dict[str, int] = {}
        for media, result in zip(imports, results, strict=True):
            payload = result.get("result")
            payload = payload if isinstance(payload, dict) else {}
            errors = payload.get("errors")
            if errors:
                raise FilmCraftError(
                    f"importing {media.path} failed: "
                    f"{json.dumps(errors, ensure_ascii=False, default=str)[:500]}"
                )
            items = payload.get("items")
            if not isinstance(items, list) or not items:
                raise FilmCraftError(f"importing {media.path} returned no item id")
            raw = items[0]
            try:
                ids[media.key] = int(raw)
            except (TypeError, ValueError) as exc:
                raise FilmCraftError(
                    f"importing {media.path} returned a non-integer item id "
                    f"{raw!r}"
                ) from exc
        return ids

    def _read_staged(self) -> bytes:
        """Read the saved project and require the v19 shape before publishing."""

        try:
            content = self._staging.read_bytes()
        except OSError as exc:
            raise FilmCraftError(
                f"FilmCraft did not save the project: {self._staging.name}: {exc}"
            ) from exc
        try:
            payload = json.loads(content)
        except (UnicodeDecodeError, ValueError) as exc:
            raise FilmCraftError("the saved project is not valid JSON") from exc
        if not isinstance(payload, dict):
            raise FilmCraftError("the saved project must be a JSON object")
        if not payload.get("format"):
            raise FilmCraftError("the saved project is missing its 'format' field")
        stored = payload.get("schema_version")
        if stored != PROJECT_SCHEMA_VERSION:
            raise FilmCraftError(
                f"unsupported project schema_version {stored!r}; expected {PROJECT_SCHEMA_VERSION}"
            )
        return content


__all__ = [
    "DEFAULT_TIMEOUT_S",
    "PROJECT_SCHEMA_VERSION",
    "BuiltProject",
    "MediaImport",
    "RoughCutBuilder",
    "ScriptRunner",
    "SequenceSettings",
]
