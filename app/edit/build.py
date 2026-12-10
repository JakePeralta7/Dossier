"""Plan -> FilmCraft command passes -> a validated v19 ``.fcproj``.

The CLI allocates ids at run time, so one static script cannot import a file,
place it and then target the placed clip. The build therefore runs ordered
passes, each saved and reopened by the next one:

1. ``import`` creates the project and imports every used source (rough-cut
   angles, audio, and any finish media) into an intermediate save;
2. ``assemble`` reopens it, creates the sequence, places the cuts and the
   optional finish media (brand, end card, SFX, captions) and saves again;
3. ``finish`` reopens that save, applies per-cut framing and the effects that
   need the clip ids the assembly returned (brand opacity, end-card transition,
   SFX gain) and saves the staging project.

Item/clip ids are read from each command result between passes. Keeping the
saves apart means a stale earlier project can never be published when a later
pass exits without writing.

The command hash covers the deterministic passes only. The save/open paths are
local plumbing that changes on every build, so the ``file.saveAs``/``file.open``
commands that carry them are appended to the executed scripts after hashing.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Protocol

import anyio

from app.edit import captions, graphics, inputs, sfx
from app.edit.commands import Command, Pass, command_hash
from app.edit.errors import FilmCraftCommandError, FilmCraftError
from app.edit.plan import FrameTarget, RoughCutPlan
from app.edit.runner import FilmCraftResult
from app.edit.ticks import ticks_to_seconds

# FilmCraft 0.21.1 reads and writes project schema 19 (see the plan's platform
# facts); a saved project with another schema is never published.
PROJECT_SCHEMA_VERSION = 19

# Three script passes plus up to four QC stills must fit the filmcraft_build
# task's 15-minute budget: 3 x 3 min + 4 x 60 s = 13 min, leaving two minutes
# for the probe, the plan, resource selection and the revision store.
DEFAULT_TIMEOUT_S = 3 * 60.0

# Frame targets are reframed with a bounded push-in, never a full crop.
_MIN_FRAMING_SCALE = 100.0
_MAX_FRAMING_SCALE = 125.0


class ScriptRunner(Protocol):
    """The runner surface a build needs; :class:`FilmCraftRunner` satisfies it."""

    async def run_script(
        self,
        commands: Iterable[Mapping[str, Any]],
        *,
        timeout_s: float,
        log_path: Path | None = None,
    ) -> list[dict[str, Any]]: ...

    async def run(
        self,
        args: Sequence[str],
        *,
        timeout_s: float,
        log_path: Path | None = None,
    ) -> FilmCraftResult: ...

    async def version(self) -> str: ...


@dataclass(frozen=True, slots=True)
class MediaImport:
    """One media file the build imports, keyed by its source key."""

    key: str
    # Dataset-relative source path or resource reference: the only path a
    # manifest/digest may carry (never the resolved host path).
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
class SfxCue:
    """One SFX placement: imported media, its cue and a bounded duration."""

    media: MediaImport
    start_s: float
    duration_s: float
    gain_db: float = sfx.SFX_GAIN_DB


@dataclass(frozen=True, slots=True)
class CaptionRequest:
    """One captions import and its style; ``sha256`` feeds the input digest."""

    srt_path: Path
    style: captions.CaptionStyle
    sha256: str = ""


@dataclass(frozen=True, slots=True)
class FinishRequest:
    """The optional finish passes and the decisions they need.

    ``finish=None`` keeps the Task 13 rough cut exactly: two passes and no
    effects. An empty request still adds framing (every cut is either reframed
    or fitted), so the builder never publishes an unframed seat cut.
    """

    brand: MediaImport | None = None
    brand_opacity: float = graphics.BRAND_OPACITY
    end_card: MediaImport | None = None
    end_card_duration_s: float = graphics.END_CARD_DEFAULT_S
    end_card_audio: bool = False
    end_card_transition: bool = False
    sfx: tuple[SfxCue, ...] = ()
    captions: CaptionRequest | None = None
    framing: Mapping[int, FrameTarget] = field(default_factory=dict)

    def record(self) -> dict[str, Any]:
        """The deterministic finish inputs, with no host path."""

        return {
            "brand": _media_record(
                self.brand, opacity=self.brand_opacity
            ),
            "end_card": _media_record(
                self.end_card,
                duration_s=self.end_card_duration_s,
                audio=self.end_card_audio,
                transition=self.end_card_transition,
            ),
            "sfx": [
                _media_record(
                    cue.media,
                    start_s=cue.start_s,
                    duration_s=cue.duration_s,
                    gain_db=cue.gain_db,
                )
                for cue in self.sfx
            ],
            "captions": (
                None
                if self.captions is None
                else {
                    "sha256": self.captions.sha256,
                    "font": self.captions.style.font,
                    "size": self.captions.style.size,
                    "margin": self.captions.style.margin,
                    "color": self.captions.style.color,
                }
            ),
            "framing": [
                {"cut": index, "cx": target.cx, "cy": target.cy}
                for index, target in sorted(self.framing.items())
            ],
        }


@dataclass(frozen=True, slots=True)
class BuiltProject:
    """The saved project bytes plus what the manifest records about them."""

    content: bytes
    command_hash: str
    filmcraft_version: str
    passes: tuple[Pass, ...]


@dataclass(frozen=True, slots=True)
class _Placed:
    """Clip ids the assembly allocated, keyed by what they belong to."""

    cuts: Mapping[int, int] = field(default_factory=dict)
    brand: int | None = None
    end_card: int | None = None
    sfx: tuple[int, ...] = ()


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
        finish: FinishRequest | None = None,
    ) -> BuiltProject:
        """Import, assemble, finish and save; returns the validated bytes."""

        if not plan.cuts:
            raise FilmCraftError("the rough-cut plan has no cuts")
        version = await self._runner.version()
        import_path = self._sidecar("import")
        assembly_path = self._sidecar("assembly")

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

            commands, tags, assembly_digest = self._assembly(
                plan,
                item_ids,
                audio_key=audio_key,
                sequence=sequence,
                finish=finish,
            )
            assembly_pass = Pass(
                name="assemble",
                commands=tuple(commands),
                input_digest=assembly_digest,
            )
            # With no finish request the assembly is the final project, so it
            # saves straight to staging exactly like the Task 13 build.
            assembly_target = self._staging if finish is None else assembly_path
            results = await self._run(
                Pass(
                    name="assemble",
                    commands=(
                        self._open_command(import_path),
                        *assembly_pass.commands,
                        self._save_command(assembly_target),
                    ),
                    input_digest=assembly_digest,
                )
            )
            placed = self._placed(tags, results[1:-1])

            passes: tuple[Pass, ...] = (import_pass, assembly_pass)
            if finish is not None:
                finish_pass = Pass(
                    name="finish",
                    commands=tuple(
                        self._finish_commands(placed, finish, sequence=sequence)
                    ),
                    input_digest=inputs.digest(finish.record()),
                )
                passes = (*passes, finish_pass)
                await self._run(
                    Pass(
                        name="finish",
                        commands=(
                            self._open_command(assembly_path),
                            *finish_pass.commands,
                            self._save_command(self._staging),
                        ),
                        input_digest=finish_pass.input_digest,
                    )
                )

            command_digest = command_hash(passes)
            content = await anyio.to_thread.run_sync(self._read_staged)
        finally:
            await anyio.to_thread.run_sync(
                partial(import_path.unlink, missing_ok=True)
            )
            await anyio.to_thread.run_sync(
                partial(assembly_path.unlink, missing_ok=True)
            )
        return BuiltProject(
            content=content,
            command_hash=command_digest,
            filmcraft_version=version,
            passes=passes,
        )

    # ------------------------------------------------------------------ passes

    def _sidecar(self, label: str) -> Path:
        """An intermediate save next to the final staging file."""

        return self._staging.with_name(
            f"{self._staging.stem}.{label}{self._staging.suffix}"
        )

    def _save_command(self, path: Path) -> Command:
        return Command(id="file.saveAs", params={"path": str(path)})

    def _open_command(self, path: Path) -> Command:
        return Command(id="file.open", params={"path": str(path)})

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

    def _assembly(
        self,
        plan: RoughCutPlan,
        item_ids: Mapping[str, int],
        *,
        audio_key: str,
        sequence: SequenceSettings,
        finish: FinishRequest | None,
    ) -> tuple[list[Command], list[tuple[str, int] | None], str]:
        """The assembly commands, one tag per command, and the input digest."""

        commands: list[Command] = []
        tags: list[tuple[str, int] | None] = []

        def add(command: Command, tag: tuple[str, int] | None = None) -> None:
            commands.append(command)
            tags.append(tag)

        add(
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
        )
        needs_v2 = finish is not None and finish.brand is not None
        needs_a2 = finish is not None and bool(finish.sfx)
        if needs_v2 or needs_a2:
            add(
                Command(
                    id="sequence.addTracks",
                    params={
                        "video": 1 if needs_v2 else 0,
                        "audio": 1 if needs_a2 else 0,
                    },
                )
            )

        for cut in plan.cuts:
            common: dict[str, Any] = {
                "seconds": cut.start_seconds,
                "sourceIn": {"seconds": cut.start_s},
                "duration": {"seconds": cut.duration_seconds},
            }
            add(
                Command(
                    id="timeline.place",
                    params={
                        "item": item_ids[cut.angle],
                        "track": "V1",
                        **common,
                        "video": True,
                        "audio": False,
                    },
                ),
                ("cut", cut.index),
            )
            if audio_key:
                add(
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

        program_duration = ticks_to_seconds(plan.duration)
        if finish is not None:
            if finish.brand is not None:
                for command in graphics.brand_place_commands(
                    item=item_ids[finish.brand.key],
                    start_s=0.0,
                    duration_s=program_duration,
                ):
                    add(command, ("brand", 0))
            if finish.end_card is not None:
                for command in graphics.end_card_place_commands(
                    item=item_ids[finish.end_card.key],
                    start_s=program_duration,
                    duration_s=finish.end_card_duration_s,
                    audio=finish.end_card_audio,
                ):
                    add(
                        command,
                        ("end_card", 0) if command.params.get("track") == "V1" else None,
                    )
            for index, cue in enumerate(finish.sfx):
                for command in sfx.sfx_place_commands(
                    item=item_ids[cue.media.key],
                    start_s=cue.start_s,
                    duration_s=cue.duration_s,
                ):
                    add(command, ("sfx", index))
            if finish.captions is not None:
                for command in captions.caption_commands(
                    srt_path=finish.captions.srt_path,
                    style=finish.captions.style,
                ):
                    add(command)

        digest = (
            plan.digest()
            if finish is None
            else inputs.digest({"plan": plan.digest(), "finish": finish.record()})
        )
        return commands, tags, digest

    def _finish_commands(
        self,
        placed: _Placed,
        finish: FinishRequest,
        *,
        sequence: SequenceSettings,
    ) -> list[Command]:
        """Effects that need the clip ids the assembly returned."""

        commands: list[Command] = []
        for cut_index in sorted(placed.cuts):
            clip = placed.cuts[cut_index]
            target = finish.framing.get(cut_index)
            if target is None:
                commands.append(
                    Command(id="clip.fitToFrame", params={"clips": [clip]})
                )
                continue
            scale = framing_scale(target)
            commands.extend(
                [
                    Command(
                        id="effects.setParam",
                        params={
                            "clip": clip,
                            "effect": "motion",
                            "param": "position",
                            "value": framing_position(target, sequence, scale),
                        },
                    ),
                    Command(
                        id="effects.setParam",
                        params={
                            "clip": clip,
                            "effect": "motion",
                            "param": "scale",
                            "value": scale,
                        },
                    ),
                ]
            )
        if placed.brand is not None:
            commands.extend(
                graphics.brand_effect_commands(
                    clip=placed.brand, opacity=finish.brand_opacity
                )
            )
        if placed.end_card is not None and finish.end_card_transition:
            commands.extend(
                graphics.end_card_transition_commands(clip=placed.end_card)
            )
        for index, clip in enumerate(placed.sfx):
            commands.extend(
                sfx.sfx_gain_commands(clip=clip, gain_db=finish.sfx[index].gain_db)
            )
        return commands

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

    def _placed(
        self,
        tags: Sequence[tuple[str, int] | None],
        results: Sequence[Mapping[str, Any]],
    ) -> _Placed:
        """Collect the clip ids of every tagged placement result."""

        cuts: dict[int, int] = {}
        brand: int | None = None
        end_card: int | None = None
        sfx_ids: list[int] = []
        for tag, result in zip(tags, results, strict=True):
            if tag is None:
                continue
            kind, index = tag
            clip = _clip_id(result, kind=kind)
            if kind == "cut":
                cuts[index] = clip
            elif kind == "brand":
                brand = clip
            elif kind == "end_card":
                end_card = clip
            elif kind == "sfx":
                sfx_ids.append(clip)
        return _Placed(
            cuts=cuts, brand=brand, end_card=end_card, sfx=tuple(sfx_ids)
        )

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


# ---------------------------------------------------------------------- finish


def _media_record(media: MediaImport | None, **extra: Any) -> dict[str, Any] | None:
    if media is None:
        return None
    return {"key": media.key, "path": media.path, **extra}


def _clip_id(result: Mapping[str, Any], *, kind: str) -> int:
    """The first clip id of one placement result."""

    payload = result.get("result")
    payload = payload if isinstance(payload, dict) else {}
    clips = payload.get("clips")
    if not isinstance(clips, list) or not clips:
        raise FilmCraftError(f"the {kind} placement returned no clip id")
    try:
        return int(clips[0])
    except (TypeError, ValueError) as exc:
        raise FilmCraftError(
            f"the {kind} placement returned a non-integer clip id {clips[0]!r}"
        ) from exc


def framing_scale(target: FrameTarget) -> float:
    """A bounded push-in: more when the subject is farther from the centre."""

    distance = max(abs(target.cx - 0.5), abs(target.cy - 0.5))
    return round(
        min(_MAX_FRAMING_SCALE, max(_MIN_FRAMING_SCALE, 100.0 + 50.0 * distance)), 3
    )


def framing_position(
    target: FrameTarget, sequence: SequenceSettings, scale: float
) -> list[float]:
    """The Motion position that brings the subject to the frame centre.

    FilmCraft's Motion position is an absolute point in sequence coordinates
    and its scale grows the picture around the anchor (the source centre). A
    source point ``(cx, cy)`` of the frame lands at
    ``centre + (point - centre) * scale``, so the offset that recentres it is
    ``(0.5 - cx) * width * scale``. The angle is assumed to share the program's
    geometry (v1: one multicam recording).
    """

    factor = scale / 100.0
    x = sequence.width / 2.0 + (0.5 - target.cx) * sequence.width * factor
    y = sequence.height / 2.0 + (0.5 - target.cy) * sequence.height * factor
    return [round(x, 3), round(y, 3)]


__all__ = [
    "DEFAULT_TIMEOUT_S",
    "PROJECT_SCHEMA_VERSION",
    "BuiltProject",
    "CaptionRequest",
    "FinishRequest",
    "MediaImport",
    "RoughCutBuilder",
    "ScriptRunner",
    "SequenceSettings",
    "SfxCue",
    "framing_position",
    "framing_scale",
]
