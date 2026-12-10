"""Keep host paths out of messages that leave the process.

Job rows, worker logs and API error bodies are readable by the operator and,
through the API, by the browser. Dataset, workspace and model paths describe
the host rather than the work, so an error may say *what* failed without
quoting *where* it lives. :func:`redact_paths` is used on text that originates
outside the app (ffmpeg, a model runtime) before it is raised or logged.
"""

from __future__ import annotations

import re

REDACTED_PATH = "<path>"

# ``C:\\dir\\file`` (or a forward-slash drive path) up to the next whitespace or
# quote. A URL never matches: its scheme is longer than one letter.
_WINDOWS_ABSOLUTE = re.compile(r"(?<![\w.])[A-Za-z]:[\\/][^\s\"'<>|*?]*")
# An absolute POSIX path. The look-behind keeps ``km/h``, ``1/2`` and the path
# part of ``https://host/a/b`` intact: only a slash that starts a token counts.
_POSIX_ABSOLUTE = re.compile(r"(?<![\w./\\-])/(?:[\w.\-@+%]+/)*[\w.\-@+%]+")

__all__ = ["REDACTED_PATH", "redact_paths"]


def redact_paths(text: str, *paths: object) -> str:
    """Replace known paths, then any absolute path, in ``text``.

    The known paths are replaced first and whole, so a path that contains a
    space is removed completely instead of up to the space.
    """

    result = str(text)
    known = {str(path) for path in paths if path}
    known |= {path.replace("\\", "/") for path in known}
    for path in sorted(known, key=len, reverse=True):
        if path:
            result = result.replace(path, REDACTED_PATH)
    result = _WINDOWS_ABSOLUTE.sub(REDACTED_PATH, result)
    return _POSIX_ABSOLUTE.sub(REDACTED_PATH, result)
