"""The single version source: installed package metadata.

``pyproject.toml`` is the only place the version is written; this module reads
it back from the installed distribution so the code never drifts from the
packaging metadata.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

__all__ = ["__version__"]

try:
    __version__ = version("dossier-client")
except PackageNotFoundError:  # pragma: no cover - only when running from source
    __version__ = "0.0.0"
