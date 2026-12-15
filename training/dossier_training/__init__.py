"""Dossier training recipes: separate environment, never imported by the app."""

# Mirrors training/pyproject.toml [project] version; read by json_logging
# so train-worker log lines carry the same version field as the app's.
__version__ = "0.1.0"
