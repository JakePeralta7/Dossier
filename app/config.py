"""Environment-driven settings.

Every setting is read from the process environment with the ``DOSSIER_`` prefix,
for example ``DOSSIER_DATABASE_URL``. Importing this module must never require a
database, a queue, or any optional backend to be reachable: defaults are enough
for the API schema to load in CI and for ``tools/export_openapi.py`` to run.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="DOSSIER_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    env: Literal["dev", "prod"] = "dev"

    # Database. The API and workers always use the async psycopg driver; the
    # migration service may point at a DDL-capable role through the separate
    # migration URL (never exposed to the API container).
    database_url: str = "postgresql+psycopg://dossier:dossier@localhost:5432/dossier"
    migration_database_url: str | None = None
    test_database_url: str = "postgresql+psycopg://dossier:devpassword@localhost:55432/dossier_test"
    db_echo: bool = False
    db_pool_size: int = 5
    db_max_overflow: int = 10
    db_pool_recycle_s: int = 1800
    db_pool_timeout_s: int = 30

    # HTTP.
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    ui_dir: Path | None = None

    # Queue. Each Compose worker pins its queue through DOSSIER_QUEUE_NAME.
    # ``queue_name`` is the queue *this* worker consumes; ``queue_names`` is the
    # set the API is allowed to enqueue to (task specs and startup checks).
    valkey_url: str = "redis://localhost:6379/0"
    queue_name: str = "cpu"
    queue_names: str = "cpu,gpu:0,gpu:1,train"
    worker_max_jobs: int = 4
    job_cancel_timeout_s: float = 2.0
    jobs_ws_poll_s: float = Field(default=1.0, ge=0.1)
    jobs_ws_limit: int = 50
    lock_ttl_ms: int = 86_400_000
    lock_heartbeat_s: float = Field(default=60.0, gt=0.0)

    @property
    def queue_name_set(self) -> frozenset[str]:
        """The configured queue names, parsed from the comma-separated value."""

        return frozenset(
            name.strip() for name in self.queue_names.split(",") if name.strip()
        )

    # Backend selection. Names are resolved from the registries at startup;
    # a typo must fail the process, not the first request.
    face_backend: str = "yunet"
    diarizer_backend: str = "sherpa"
    asd_backend: str = "light-asd"
    voice_backend: str = "eres2net"
    face_embed_backend: str | None = None

    # Matching gates. A wrong name is worse than a missed one.
    match_floor: float = Field(default=0.65, ge=0.0, le=1.0)
    match_margin: float = Field(default=0.06, ge=0.0, le=1.0)

    # Active-speaker hysteresis.
    asd_floor: float = Field(default=0.5, ge=0.0, le=1.0)
    asd_ratio: float = Field(default=1.4, ge=1.0)
    asd_hold_s: float = Field(default=0.4, ge=0.0)
    asd_min_run_s: float = Field(default=0.3, ge=0.0)

    # Data roots. These are volume mounts in Compose, never repository paths.
    data_dir: Path = Path("/data")
    datasets_dir: Path = Path("/data/datasets")
    # Multipart uploads are staged here, then moved into datasets_dir. The
    # system temporary directory is deliberately outside the dataset volume.
    upload_dir: Path = Field(
        default_factory=lambda: Path(tempfile.gettempdir()) / "dossier-uploads"
    )
    models_dir: Path = Path("/data/models")
    runs_dir: Path = Path("/data/runs")
    exports_dir: Path = Path("/data/exports")
    retention_days: int = 365


settings = Settings()
