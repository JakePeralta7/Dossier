"""FilmCraft CLI errors.

The runner raises these plain exceptions; the service layer maps them to domain
errors when editing becomes a product feature. Nothing here imports FastAPI or
:mod:`app.core.exceptions`, so the runner stays reusable infrastructure.
"""

from __future__ import annotations


class FilmCraftError(Exception):
    """Base class for FilmCraft CLI failures."""


class FilmCraftVersionError(FilmCraftError):
    """The CLI is missing, unparsable, or not the pinned version."""


class FilmCraftTimeout(FilmCraftError):
    """The CLI missed its deadline and its process group was killed."""


class FilmCraftCommandError(FilmCraftError):
    """The CLI exited nonzero or emitted an unparsable script line.

    ``line`` is the 1-based script line that failed (when known), ``exit_code``
    the CLI's exit status, and ``stderr_tail`` the end of its stderr for logs.
    """

    def __init__(
        self,
        message: str,
        *,
        line: int | None = None,
        exit_code: int | None = None,
        stderr_tail: str = "",
    ) -> None:
        super().__init__(message)
        self.line = line
        self.exit_code = exit_code
        self.stderr_tail = stderr_tail


__all__ = [
    "FilmCraftCommandError",
    "FilmCraftError",
    "FilmCraftTimeout",
    "FilmCraftVersionError",
]
