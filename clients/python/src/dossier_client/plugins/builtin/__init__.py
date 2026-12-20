"""The built-in plugin set.

Defaults used by the client: URL guard, bearer auth, correlation, redaction and
the read-only guard (disabled by default).
"""

from .auth import AuthPlugin
from .correlation import CorrelationPlugin
from .read_only import ReadOnlyGuardPlugin
from .redaction import REDACTED, RedactionPlugin
from .url_guard import UrlGuardPlugin

__all__ = [
    "REDACTED",
    "AuthPlugin",
    "CorrelationPlugin",
    "ReadOnlyGuardPlugin",
    "RedactionPlugin",
    "UrlGuardPlugin",
]
