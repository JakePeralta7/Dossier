"""One canonical JSON spelling for every content digest in the app.

Every digest is a SHA-256 over this spelling: sorted keys, compact separators
and UTF-8 text (no ASCII escaping), so the same value digests identically on
every host and a stored manifest can be re-derived from its inputs.

Two policies are explicit rather than incidental:

- Non-ASCII text stays UTF-8: ``ensure_ascii=False``. Stored revision hashes
  must re-derive, and command text is documented as UTF-8 without escaping.
- A non-JSON leaf hashes as its ``str()`` spelling. A caller whose type has an
  unstable ``str()`` (a default repr, an address) must convert it to
  JSON-native data first.
"""

from __future__ import annotations

import hashlib
import json


def _non_json_text(value: object) -> str:
    """Explicit policy: a non-JSON leaf hashes as its ``str()`` spelling."""
    return str(value)


def canonical_json(value: object) -> str:
    """One deterministic JSON spelling: sorted keys, compact, UTF-8 text."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=_non_json_text,
    )


def canonical_digest(value: object) -> str:
    """The SHA-256 of :func:`canonical_json`, as lowercase hex."""
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


__all__ = ["canonical_digest", "canonical_json"]
