"""FilmCraft command lines and passes.

A :class:`Command` is one JSONL line for ``filmcraft-cli run -``; a
:class:`Pass` groups the commands of one CLI invocation with a name and the
digest of its inputs. The builder concatenates passes and hashes the
deterministic ones, so a stored revision can be traced back to the exact script
that produced it.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from app.edit.inputs import digest


@dataclass(frozen=True, slots=True)
class Command:
    """One FilmCraft command: an id and its JSON parameters."""

    id: str
    params: Mapping[str, Any] = field(default_factory=dict)

    def body(self) -> dict[str, Any]:
        return {"id": self.id, "params": dict(self.params)}

    def line(self) -> str:
        """One JSONL line: UTF-8 text, no ASCII escaping, trailing newline."""

        return json.dumps(self.body(), ensure_ascii=False) + "\n"


@dataclass(frozen=True, slots=True)
class Pass:
    """One ``filmcraft-cli run -`` invocation and the digest of its inputs."""

    name: str
    commands: tuple[Command, ...] = ()
    input_digest: str = ""

    def bodies(self) -> list[dict[str, Any]]:
        return [command.body() for command in self.commands]


def script(passes: Iterable[Pass]) -> str:
    """The JSONL text of every pass's commands, in order."""

    return "".join(command.line() for pass_ in passes for command in pass_.commands)


def command_hash(passes: Iterable[Pass]) -> str:
    """A stable SHA-256 of the passes' names, input digests and commands."""

    return digest(
        [
            {
                "name": pass_.name,
                "input": pass_.input_digest,
                "commands": pass_.bodies(),
            }
            for pass_ in passes
        ]
    )


__all__ = ["Command", "Pass", "command_hash", "script"]
