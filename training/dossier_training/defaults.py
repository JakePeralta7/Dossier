"""Canonical defaults shared across the train profile.

Training runs in its own environment and must never import ``app/`` (the
import-linter contract), so deployment defaults that the app also knows about
are defined here once instead of copied into every training module.
"""

from __future__ import annotations

DEFAULT_DATABASE_URL = "postgresql+psycopg://dossier:dossier@localhost:5432/dossier"
