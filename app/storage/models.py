"""Models download cache: bucket artifacts materialized under ``models_dir``.

In ``s3`` mode the model artifacts live in the bucket under the ``models/``
prefix (mirroring their ``models_dir``-relative paths); backend constructors
still receive plain local paths, so a worker materializes what it needs
before anything loads a model. Materialization reuses the Tier 2
working-set cache rooted at ``models_dir``: download to a sibling temp,
verify HEAD (size + opaque version) and SHA-256 where the caller records
one, publish with ``os.replace``, and validate later hits by HEAD + sidecar
- never existence-only. Snapshot directories (the faster-whisper
CTranslate2 trees) materialize whole: their prefix is listed exhaustively
first, then every object is filled. The cache is derived data: the bucket
copy is authoritative, and a miss simply refills.

Paths an operator pinned *outside* ``models_dir`` (an explicit
``DOSSIER_*_MODEL_PATH``) are host files by definition and are never
bucket keys; startup materialization skips them.
"""

from __future__ import annotations

import threading
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

from app.core.exceptions import StorageNotFoundError
from app.services.paths import model_key
from app.storage.cache import WorkingSetCache

if TYPE_CHECKING:
    from app.config import Settings
    from app.storage.base import ObjectStore

#: Configured single-file model settings (relative to ``models_dir``).
MODEL_FILE_SETTINGS = (
    "face_model_path",
    "diarization_segmentation_model",
    "diarization_embedding_model",
    "voice_model_path",
    "asd_model_path",
    "face_embed_model_path",
    "vad_model_path",
    "asr_sherpa_encoder",
    "asr_sherpa_decoder",
    "asr_sherpa_tokens",
)
#: Configured whole-snapshot directory settings (faster-whisper trees).
MODEL_TREE_SETTINGS = ("asr_model_path", "asr_hebrew_model_path")


def relative_under_models(path: Path | str, models_dir: Path | str) -> str | None:
    """``path`` as a POSIX path under ``models_dir``, or None when outside."""

    base = Path(models_dir).resolve()
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = base / candidate
    try:
        resolved = candidate.resolve()
    except OSError:
        return None
    if not resolved.is_relative_to(base) or resolved == base:
        return None
    return resolved.relative_to(base).as_posix()


def configured_model_relatives(config: Settings) -> tuple[list[str], list[str]]:
    """``(files, trees)``: configured model paths under ``models_dir``.

    Absolute host paths outside the root (and unset optionals) are skipped:
    they resolve as local files in every mode.
    """

    files: list[str] = []
    for field_name in MODEL_FILE_SETTINGS:
        value = getattr(config, field_name, None)
        if value is None:
            continue
        relative = relative_under_models(value, config.models_dir)
        if relative is not None:
            files.append(relative)
    trees: list[str] = []
    for field_name in MODEL_TREE_SETTINGS:
        value = getattr(config, field_name, None)
        if value is None:
            continue
        relative = relative_under_models(value, config.models_dir)
        if relative is not None:
            trees.append(relative)
    return files, trees


class ModelDownloadCache:
    """The ``models/`` bucket prefix mirrored into ``models_dir``."""

    def __init__(self, models_dir: Path, *, max_bytes: int) -> None:
        self._models_dir = Path(models_dir).resolve()
        self._cache = WorkingSetCache(self._models_dir, max_bytes=max_bytes)

    @property
    def models_dir(self) -> Path:
        return self._models_dir

    async def materialize_file(
        self,
        store: ObjectStore,
        relative_path: str,
        *,
        expect_sha256: str | None = None,
    ) -> Path:
        """Fill (or validate) one artifact at ``<models_dir>/<relative>``.

        An ``.onnx`` artifact exported with external data (the vendored
        Light-ASD export: ``asd.onnx`` + ``asd.onnx.data``) also fetches its
        ``<name>.data`` sidecar when the bucket has one: ONNX Runtime
        resolves external data beside the model file, so the graph alone
        does not load. A missing sidecar is fine (embedded weights).
        """

        path = await self._materialize_one(
            store, relative_path, expect_sha256=expect_sha256
        )
        if relative_path.endswith(".onnx"):
            with suppress(StorageNotFoundError):
                await self._materialize_one(store, f"{relative_path}.data")
        return path

    async def _materialize_one(
        self,
        store: ObjectStore,
        relative_path: str,
        *,
        expect_sha256: str | None = None,
    ) -> Path:
        return await self._cache.materialize(
            store,
            model_key(relative_path),
            expect_sha256=expect_sha256,
            cache_relpath=relative_path,
        )

    async def materialize_tree(
        self, store: ObjectStore, relative_dir: str
    ) -> list[Path]:
        """Fill a whole snapshot directory from an exhaustive prefix listing."""

        prefix = f"{model_key(relative_dir)}/"
        entries = [entry async for entry in store.list_objects(prefix)]
        files = [entry for entry in entries if not entry.is_prefix]
        if not files:
            raise StorageNotFoundError("object was not found in object storage")
        paths: list[Path] = []
        for entry in files:
            relative = entry.key.removeprefix("models/")
            paths.append(await self.materialize_file(store, relative))
        return paths

    async def ensure_configured(
        self, store: ObjectStore, config: Settings
    ) -> list[Path]:
        """Materialize every configured model file and snapshot tree."""

        files, trees = configured_model_relatives(config)
        paths: list[Path] = []
        for relative in files:
            paths.append(await self.materialize_file(store, relative))
        for relative in trees:
            paths.extend(await self.materialize_tree(store, relative))
        return paths


_CACHES: dict[tuple[Path, int], ModelDownloadCache] = {}
_CACHES_LOCK = threading.Lock()


def shared_model_cache(models_dir: Path, max_bytes: int) -> ModelDownloadCache:
    """One process-wide download cache per ``(models_dir, cap)``.

    Mirrors the working-set cache singleton: concurrent startup/Pensieve
    materialization in one process shares pin state and validity sidecars.
    """

    key = (Path(models_dir).resolve(), max_bytes)
    with _CACHES_LOCK:
        existing = _CACHES.get(key)
        if existing is None:
            existing = ModelDownloadCache(Path(models_dir), max_bytes=max_bytes)
            _CACHES[key] = existing
        return existing


async def ensure_configured_models(
    store: ObjectStore,
    config: Settings,
    *,
    cache: ModelDownloadCache | None = None,
) -> list[Path]:
    """Materialize the configured models for ``config`` (worker startup)."""

    resolved = cache or shared_model_cache(
        config.models_dir, config.storage_cache_max_bytes
    )
    return await resolved.ensure_configured(store, config)


__all__ = [
    "MODEL_FILE_SETTINGS",
    "MODEL_TREE_SETTINGS",
    "ModelDownloadCache",
    "configured_model_relatives",
    "ensure_configured_models",
    "relative_under_models",
    "shared_model_cache",
]
