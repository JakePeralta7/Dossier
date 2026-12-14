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
REDACTED_URL = "<url>"

# ``C:\\dir\\file`` (or a forward-slash drive path) up to the next whitespace or
# quote. A URL never matches: its scheme is longer than one letter.
_WINDOWS_ABSOLUTE = re.compile(r"(?<![\w.])[A-Za-z]:[\\/][^\s\"'<>|*?]*")
# An absolute POSIX path. The look-behind keeps ``km/h``, ``1/2`` and the path
# part of ``https://host/a/b`` intact: only a slash that starts a token counts.
_POSIX_ABSOLUTE = re.compile(r"(?<![\w./\\-])/(?:[\w.\-@+%]+/)*[\w.\-@+%]+")
# A whole http(s) URL token, so a *signed* URL can be scrubbed whole below.
_URL_TOKEN = re.compile(r"https?://[^\s\"'<>|]+", re.IGNORECASE)
# Query parameter names (lowercased) that turn a URL into a bearer credential:
# a presigned S3 URL must never reach a job row, log line or API error body.
_SIGNED_URL_PARAMS = frozenset(
    {"x-amz-signature", "x-amz-credential", "signature", "awsaccesskeyid"}
)

__all__ = ["REDACTED_PATH", "REDACTED_URL", "redact_paths"]


def _scrub_signed_url(match: re.Match[str]) -> str:
    url = match.group(0)
    # Trailing sentence punctuation is not part of the URL token.
    core = url.rstrip(";,.)]}:!")
    suffix = url[len(core) :]
    query = core.partition("?")[2].split("#", 1)[0]
    if not query:
        return url
    names = {part.split("=", 1)[0].strip().lower() for part in query.split("&")}
    return REDACTED_URL + suffix if names & _SIGNED_URL_PARAMS else url


def redact_paths(text: str, *paths: object) -> str:
    """Replace known paths, then any absolute path, in ``text``.

    The known paths are replaced first and whole, so a path that contains a
    space is removed completely instead of up to the space. A URL carrying
    signature query parameters (a presigned object-store URL) is replaced
    whole with ``<url>`` before the path patterns run; plain URLs and
    fractions such as ``1/2 km/h`` stay intact.
    """

    result = str(text)
    known = {str(path) for path in paths if path}
    known |= {path.replace("\\", "/") for path in known}
    for path in sorted(known, key=len, reverse=True):
        if path:
            result = result.replace(path, REDACTED_PATH)
    result = _URL_TOKEN.sub(_scrub_signed_url, result)
    result = _WINDOWS_ABSOLUTE.sub(REDACTED_PATH, result)
    return _POSIX_ABSOLUTE.sub(REDACTED_PATH, result)
