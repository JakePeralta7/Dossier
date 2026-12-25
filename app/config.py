"""Bootstrap environment settings plus the PostgreSQL persisted-settings contract.

Durable runtime settings, encrypted secrets and the setup completion marker
live in PostgreSQL (tables ``settings_values``, ``settings_secrets`` and
``settings_state``, added by migration ``0025`` and loaded through
:mod:`app.services.settings_store`). Precedence for runtime fields is
**explicit init kwargs > persisted PostgreSQL values > code defaults**.
Environment *variables* for runtime/persisted fields are never live
configuration: they are only read once by the legacy importer when PostgreSQL
has no value yet (names-only warnings). Bootstrap-only fields stay
environment/init/default driven. No env *file* is ever read (``env_file`` was
removed - a stray env file in the working directory has no effect).

Importing this module must never require a database, a queue, or any optional
backend to be reachable: defaults are enough for the API schema to load in CI
and for ``tools/export_openapi.py`` to run, and an absent or incomplete S3
configuration imports cleanly in setup mode (see ``setup_complete`` on
:class:`Settings`; live S3 completeness is ``app.storage.resolve_s3_config``).

Every Settings field except the explicit BOOTSTRAP_ONLY_FIELDS allowlist is
persisted (paths stored as JSON strings and validated back into Paths).

The old ``<config_dir>/settings.json`` file (schema version 1+) and
``<config_dir>/secrets/*`` files are read-only legacy sources during the
one-time import; they are never written or read afterwards and are left
untouched on disk as an archive. ``DOSSIER_SETTINGS_KEY`` is bootstrap-only
encryption material for stored secrets (never logged, never persisted).
"""

from __future__ import annotations

import tempfile
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import (
    Field,
    PrivateAttr,
    SecretStr,
    StringConstraints,
    field_validator,
    model_validator,
)
from pydantic.fields import FieldInfo
from pydantic_settings import (
    BaseSettings,
    EnvSettingsSource,
    NoDecode,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)
from sqlalchemy.engine import make_url

# Model file names below ``models_dir``. ``tools/fetch_models.py`` downloads the
# public artifacts; the ASD artifact is a pinned local export of the vendored
# MIT Light-ASD checkpoint (see docs/models.md).
YUNET_MODEL_FILENAME = "face_detection_yunet_2023mar.onnx"
# OpenCV Zoo's SFace recognizer (Apache-2.0): 128-d output, stored zero-padded.
SFACE_MODEL_FILENAME = "face_recognition_sface_2021dec.onnx"
DIARIZATION_SEGMENTATION_FILENAME = "sherpa-onnx-pyannote-segmentation-3-0/model.onnx"
DIARIZATION_EMBEDDING_FILENAME = "3dspeaker_speech_eres2net_sv_zh-cn_16k-common.onnx"
# The upstream *base* artifact is 512-d; the plan's vector(192) column and the
# startup dimension check require this 192-d ERes2Net variant.
ASD_MODEL_FILENAME = "asd.onnx"
# M7's fine-tuned export (written by `dossier_training.run export-voice`). It is
# a feature-input graph and therefore uses the `eres2net-onnx` backend rather
# than `eres2net` (sherpa's waveform front end).
VOICE_EXPORT_FILENAME = "voice.onnx"
# Pinned local export of SpeechBrain's `spkrec-ecapa-voxceleb` ECAPA-TDNN
# checkpoint (Apache-2.0; written by `dossier_training.run export-ecapa`). It
# is also a feature-input graph and uses the `ecapa-onnx` backend, which
# hard-requires the 192-d output `voiceprint.embedding` (vector(192)) expects.
ECAPA_EXPORT_FILENAME = "ecapa.onnx"
# Local speech recognition. ``tools/fetch_models.py`` pins two CTranslate2
# snapshots of Whisper large-v3-turbo (five files each): the multilingual
# default and a Hebrew fine-tune. The sherpa-onnx fallback reads three
# ``sherpa-onnx-whisper-small`` files instead (see docs/models.md).
ASR_MODEL_DIRNAME = "faster-whisper-large-v3-turbo-ct2"
ASR_HEBREW_MODEL_DIRNAME = "faster-whisper-large-v3-turbo-ct2-he"
SHERPA_WHISPER_ENCODER_FILENAME = "sherpa-onnx-whisper-small/small-encoder.int8.onnx"
SHERPA_WHISPER_DECODER_FILENAME = "sherpa-onnx-whisper-small/small-decoder.int8.onnx"
SHERPA_WHISPER_TOKENS_FILENAME = "sherpa-onnx-whisper-small/small-tokens.txt"

# A Whisper language code: two or three lowercase ASCII letters (``he``, ``en``,
# ``yue``). A typo is a startup failure, not a failed transcription job.
AsrLanguage = Annotated[str, StringConstraints(pattern=r"^[a-z]{2,3}$")]

# ------------------------------------------------------------- persisted layer

PERSISTED_SETTINGS_SCHEMA_VERSION = 1
PERSISTED_SETTINGS_FILENAME = "settings.json"
DEFAULT_CONFIG_DIR = Path("/config")

#: Explicit bootstrap-only allowlist (strict env allowlist per user correction
#: 2026-12-16): these fields are never stored in PostgreSQL and remain
#: environment/init/default driven because they are needed before settings can
#: load or are cryptographic/process bootstrap material.
BOOTSTRAP_ONLY_FIELDS: frozenset[str] = frozenset(
    {
        "env",
        "config_dir",
        "settings_key",
        "database_url",
        "database_password_file",
        "migration_database_url",
        "db_echo",
        "db_pool_size",
        "db_max_overflow",
        "db_pool_recycle_s",
        "db_pool_timeout_s",
        "api_host",
        "api_port",
        "ui_dir",
        "filmcraft_ui_dir",
        "valkey_url",
        "editor_token_secret",
        "queue_name",
        "worker_max_jobs",
    }
)

#: Model-path fields whose declared defaults rebase on ``models_dir``.
MODEL_PATH_FIELDS: frozenset[str] = frozenset(
    {
        "face_model_path",
        "diarization_segmentation_model",
        "diarization_embedding_model",
        "voice_model_path",
        "asd_model_path",
        "face_embed_model_path",
        "vad_model_path",
        "asr_model_path",
        "asr_hebrew_model_path",
        "asr_sherpa_encoder",
        "asr_sherpa_decoder",
        "asr_sherpa_tokens",
    }
)

#: Runtime secrets encrypted at rest in PostgreSQL (key -> ciphertext column).
PERSISTED_SECRET_FIELDS: frozenset[str] = frozenset(
    {
        "s3_access_key",
        "s3_secret_key",
        "oidc_client_secret",
    }
)

# Derived after the Settings class is declared: EVERY Settings field except
# the explicit bootstrap-only allowlist and secret fields is UI-owned/persisted.
PERSISTED_FIELDS: frozenset[str] = frozenset()
PERSISTED_ALL_FIELDS: frozenset[str] = PERSISTED_SECRET_FIELDS


def persisted_settings_path(config_dir: Path | str) -> Path:
    """Legacy archive location: ``<config_dir>/settings.json`` (import only)."""

    return Path(config_dir) / PERSISTED_SETTINGS_FILENAME


#: Env vars whose present-but-blank value means "absent" instead of shadowing
#: defaults with an empty string (config_dir is bootstrap-only).
_BLANK_AS_ABSENT_ENV_FIELDS: frozenset[str] = frozenset({"config_dir"})


class _BlankAsAbsentEnvSource(EnvSettingsSource):
    """Env source dropping blank values for :data:`_BLANK_AS_ABSENT_ENV_FIELDS`."""

    def get_field_value(self, field: FieldInfo, field_name: str) -> tuple[Any, str, bool]:
        value, key, is_complex = super().get_field_value(field, field_name)
        if (
            field_name in _BLANK_AS_ABSENT_ENV_FIELDS
            and isinstance(value, str)
            and not value.strip()
        ):
            return None, key, is_complex
        return value, key, is_complex

    def __call__(self) -> dict[str, Any]:
        data = super().__call__()
        for field_name in _BLANK_AS_ABSENT_ENV_FIELDS:
            value = data.get(field_name)
            if isinstance(value, str) and not value.strip():
                data.pop(field_name, None)
        return data


class _BootstrapEnvSource(_BlankAsAbsentEnvSource):
    """Environment source restricted to bootstrap-only fields.

    Runtime/persisted fields (including secrets) are deliberately removed:
    their environment variables are read only once by the legacy PostgreSQL
    importer and are never live configuration afterwards (DD1/ADR 0009).
    """

    def get_field_value(self, field: FieldInfo, field_name: str) -> tuple[Any, str, bool]:
        if field_name in PERSISTED_ALL_FIELDS:
            return None, field_name, False
        return super().get_field_value(field, field_name)

    def __call__(self) -> dict[str, Any]:
        data = super().__call__()
        for field_name in PERSISTED_ALL_FIELDS:
            data.pop(field_name, None)
        return data


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="DOSSIER_",
        extra="ignore",
        case_sensitive=False,
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """init > bootstrap env > defaults; dotenv is dropped entirely.

        ``env_file`` is gone from the config *and* the dotenv source is not
        returned, so no env file (even an explicitly passed ``_env_file``)
        is ever read. Environment variables for runtime/persisted fields are
        stripped in the bootstrap env source: PostgreSQL is the only live
        persisted layer.
        """

        bootstrap_env = _BootstrapEnvSource(settings_cls)
        return init_settings, bootstrap_env, file_secret_settings

    _explicit_init_fields: frozenset[str] = PrivateAttr(default=frozenset())
    _persisted_setup_completed_at: datetime | None = PrivateAttr(default=None)
    _persisted_secret_errors: dict[str, str] = PrivateAttr(default_factory=dict)
    _persisted_secret_keys: frozenset[str] = PrivateAttr(default=frozenset())
    _persisted_applied_fields: set[str] = PrivateAttr(default_factory=set)

    def __init__(self, **values: Any) -> None:
        super().__init__(**values)
        key_text = self.settings_key.get_secret_value()
        if key_text and len(key_text) < 32:
            from app.core.settings_errors import SettingsKeyInvalidError

            raise SettingsKeyInvalidError()
        # Provenance for the live storage resolver: fields the caller set
        # explicitly win over the live PostgreSQL persisted layer.
        self._explicit_init_fields = frozenset(name for name in values if not name.startswith("_"))

    env: Literal["dev", "prod"] = "dev"

    # Legacy config volume location (state-cookie HMAC key and the read-only
    # legacy import sources). Bootstrap-owned like the database DSN.
    config_dir: Path = DEFAULT_CONFIG_DIR

    # Bootstrap-only encryption key for secrets stored in PostgreSQL
    # (SecretStr; >= 32 chars; never logged or persisted). Missing/blank means
    # secret writes fail closed with a coded error and stored secrets cannot
    # be decrypted.
    settings_key: SecretStr = SecretStr("")

    @field_validator("settings_key", mode="before")
    @classmethod
    def _normalize_settings_key(cls, value: Any) -> Any:
        if value is None:
            return SecretStr("")
        if isinstance(value, SecretStr):
            return SecretStr(value.get_secret_value().strip())
        if isinstance(value, str):
            return SecretStr(value.strip())
        return value

    # Database. The API and workers always use the async psycopg driver; the
    # migration service may point at a DDL-capable role through the separate
    # migration URL (never exposed to the API container).
    database_url: str = "postgresql+psycopg://dossier:dossier@localhost:5432/dossier"
    # Compose passes the Postgres password as a file secret instead of an
    # environment value. When set, the password is injected into database_url
    # at startup so it never appears in the container environment.
    database_password_file: Path | None = None
    migration_database_url: str | None = None
    db_echo: bool = False
    db_pool_size: int = 5
    db_max_overflow: int = 10
    db_pool_recycle_s: int = 1800
    db_pool_timeout_s: int = 30

    # HTTP.
    api_host: str = "127.0.0.1"
    api_port: int = 80
    ui_dir: Path | None = None
    filmcraft_ui_dir: Path | None = None
    # Host-header allowlist (post-setup DNS-rebinding defense, Nextcloud
    # ``trusted_domains`` pattern). Env ``DOSSIER_TRUSTED_HOSTS`` is a legacy
    # import source (comma-separated) only; the persisted PostgreSQL value
    # is the live configuration. ``testserver``/``test`` are the Starlette TestClient /
    # httpx in-process transport hostnames: they never occur on a real
    # network path - a rebinding browser page cannot make a victim resolve
    # those names to loopback through public DNS - so listing them by
    # default only keeps in-process tests working. Loopback names are
    # always permitted on top of this list (see ``trusted_host_set``).
    trusted_hosts: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: [
            "localhost",
            "127.0.0.1",
            "::1",
            "testserver",
            "test",
        ]
    )

    @field_validator("trusted_hosts", mode="before")
    @classmethod
    def _trusted_hosts_may_be_csv(cls, value: Any) -> Any:
        """Accept the comma-separated env form as well as a list."""

        if value is None:
            return []
        if isinstance(value, str):
            return [part.strip() for part in value.split(",") if part.strip()]
        return value

    @field_validator("config_dir", mode="before")
    @classmethod
    def _blank_config_dir_is_the_default(cls, value: Any) -> Any:
        """Blank/``"."`` config dirs are absent, never ``Path(".")``.

        Env blanks are already dropped by :class:`_BlankAsAbsentEnvSource`;
        this covers an explicit blank init kwarg.
        """

        if value is not None and str(value).strip() in {"", "."}:
            return DEFAULT_CONFIG_DIR
        return value

    @field_validator("s3_region", mode="before")
    @classmethod
    def _blank_s3_region_is_the_default(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return "us-east-1"
        return value

    @field_validator("s3_addressing_style", mode="before")
    @classmethod
    def _blank_s3_addressing_style_is_the_default(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return "path"
        return value

    @property
    def trusted_host_set(self) -> frozenset[str]:
        """Normalised effective allowlist: configured hosts plus loopback/tests.

        Loopback names are always permitted (the plan's rebinding defense
        keeps local operator access working even when the operator pins an
        explicit LAN hostname), as are the in-process test hostnames above.
        Entries are lowercased and stripped of brackets/ports so ``[::1]``
        and ``::1`` compare equal.
        """

        def normalise(entry: Any) -> str:
            text = str(entry).strip().lower()
            if text.startswith("[") and "]" in text:
                text = text[1 : text.index("]")]
            elif text.count(":") == 1 and not text.startswith("::"):
                text = text.split(":", 1)[0]
            return text.strip("[]").rstrip(".")

        # Tolerate a plain string assigned directly (tests monkeypatch the
        # field, bypassing the validator): treat it as the CSV env form.
        entries: Any = self.trusted_hosts
        if isinstance(entries, str):
            entries = [part for part in entries.split(",") if part.strip()]
        hosts = {normalise(entry) for entry in entries}
        hosts |= {"localhost", "127.0.0.1", "::1", "testserver", "test"}
        return frozenset(host for host in hosts if host)

    # Queue. Each Compose worker pins its queue through DOSSIER_QUEUE_NAME and
    # DOSSIER_WORKER_MAX_JOBS (bootstrap-only per-worker deployment wiring, not
    # UI-owned/persisted). ``queue_name`` is the queue *this* worker consumes;
    # ``queue_names`` is the UI-owned set the API may enqueue to.
    valkey_url: str = "redis://localhost:6379/0"
    queue_name: str = "cpu"
    queue_names: str = "cpu,gpu:0,gpu:1,train,edit"
    # Experiment only: route by the configured device instead of the task's
    # spec queue. A kind with a device knob goes to ``gpu:0`` only when that
    # queue is enabled and the knob selects a non-CPU device; other GPU-queue
    # kinds (no knob, CPU ONNX backends) fall back to ``cpu``. Off by default:
    # the registered spec queue is the routing.
    route_by_device: bool = False
    worker_max_jobs: int = 4
    job_cancel_timeout_s: float = 2.0
    jobs_ws_poll_s: float = Field(default=1.0, ge=0.1)
    jobs_ws_limit: int = 50
    # GPU lease: a short TTL (5 minutes) with a heartbeat at one third of it.
    # The heartbeat is the only thing that keeps a long task's lock alive, so a
    # crashed worker frees the device within one TTL instead of a day.
    lock_ttl_ms: int = Field(default=300_000, gt=0)
    lock_heartbeat_s: float = Field(default=100.0, gt=0.0)

    # FilmCraft CLI (the dedicated `edit` worker). The binary is baked into the
    # FilmCraft image and its version is asserted at worker startup; the data
    # directory lives on the tmpfs because the container is read-only.
    filmcraft_cli_path: Path = Path("/usr/local/bin/filmcraft-cli")
    filmcraft_expected_version: str = "0.21.1"
    # A saved .fcproj is bounded before it is parsed or written. 64 MiB is far
    # above a real episode project but small enough to hold in memory.
    edit_max_project_bytes: int = Field(default=67_108_864, ge=1)
    # Caption track style: the font family comes from the show's font resource
    # (or FilmCraft's bundled fallback); the margin is a fraction of the frame
    # height, as FilmCraft takes it (0..0.45).
    captions_font_size: float = Field(default=42.0, gt=0)
    captions_margin: float = Field(default=0.06, ge=0, le=0.45)
    captions_color: str = "#ffffff"
    # Render/export bounds for the `edit` worker. One QC still is a short CLI
    # call; an export runs for hours and is bounded by the task timeout (4 h)
    # with this per-call budget as the inner deadline.
    render_still_timeout_s: float = Field(default=60.0, gt=0)
    render_max_stills: int = Field(default=8, ge=1, le=32)
    export_timeout_s: float = Field(default=3 * 3600.0, gt=0)
    export_max_bytes: int = Field(default=32 * 1024**3, ge=1)
    # Browser editor capability sessions. The secret is optional: unset means a
    # random process-local secret (sessions die on restart, fine for localhost
    # v1). The token is a capability, not authentication, and is never logged.
    editor_token_secret: str | None = None
    editor_token_ttl_s: int = Field(default=43_200, ge=1)

    @property
    def queue_name_set(self) -> frozenset[str]:
        """The configured queue names, parsed from the comma-separated value."""

        return frozenset(name.strip() for name in self.queue_names.split(",") if name.strip())

    @property
    def setup_complete(self) -> bool:
        """Whether the PostgreSQL setup state carries a completion marker.

        The value is applied by the live settings loader after reading/refresh;
        this property never reads the legacy file.
        """

        return self._persisted_setup_completed_at is not None

    @property
    def oidc_client_secret_unavailable(self) -> bool:
        """True when a stored OIDC client secret exists but cannot be decrypted."""

        return "oidc_client_secret" in self._persisted_secret_errors

    # Backend selection. Names are resolved from the registries at startup;
    # a typo must fail the process, not the first request.
    face_backend: str = "yunet"
    diarizer_backend: str = "sherpa"
    asd_backend: str = "light-asd"
    # ASD runs for every analysis unless a caller or this flag disables it.
    # The ONNX artifact runs on any worker; "cpu" is the portable device and a
    # CUDA device string (for example "0") selects the CUDA provider when the
    # worker's onnxruntime build has one.
    include_asd: bool = True
    asd_device: str = "cpu"
    # Turn fusion over per-frame ASD scores (see ``TrackService._fuse_asd``):
    # asd_smoothing_frames median-smooths each track's frame scores
    # (5 = centred +-2 frames, the decision-time default; 1 keeps them
    # as-is), asd_competition divides each contested
    # timestamp's scores by that timestamp's max across the program angle's
    # tracks, and ``asd_aggregation`` reduces a track's in-turn frames to
    # its turn score. The defaults are centred 5-frame smoothing, no
    # competition, max frame; no golden labels exist yet to validate
    # anything else.
    asd_aggregation: Literal["max", "mean", "top_quartile", "median"] = "max"
    asd_smoothing_frames: int = Field(default=5, ge=1)
    asd_competition: bool = False
    # Landmark-warped tracked crops for ASD (per-detection boxes/landmarks
    # from ``face_track.detections``). Default off: the historical
    # median-box 1.5x crop is used regardless of stored detections until
    # golden labels validate the tracked path. When enabled, a detection
    # may be used only within 2.0 s of the target timestamp.
    asd_tracked_crops: bool = False
    # ``silero`` uses the Silero VAD ONNX model through sherpa-onnx when
    # ``vad_model_path`` is set and the worker extra is installed; it falls
    # back to the energy VAD otherwise. ``energy`` always uses the energy VAD.
    # Names are validated against the VAD_BACKENDS registry at startup.
    vad_backend: str = Field(
        default="silero",
        json_schema_extra={"options_registry": "vad-backends"},
    )
    # ``voice_backend`` selects the extractor. Keep ``eres2net`` (sherpa) for
    # the published Pensieve model; use ``eres2net-onnx`` with
    # ``DOSSIER_VOICE_MODEL_PATH=/data/models/voice.onnx`` for M7's fine-tune,
    # or ``ecapa-onnx`` with ``DOSSIER_VOICE_MODEL_PATH=/data/models/ecapa.onnx``
    # for the pinned SpeechBrain ECAPA-TDNN export.
    voice_backend: str = "eres2net"
    # Voice per-window embedding (``TrackService.embed_voices``): each
    # cluster's turns are cut into ``voice_window_s`` windows, windows
    # shorter than ``voice_min_window_s`` are dropped, and at most
    # ``voice_max_windows`` windows spread evenly over the cluster's speech
    # timeline are embedded and pooled into the centroid.
    voice_window_s: float = Field(default=4.0, gt=0)
    voice_min_window_s: float = Field(default=1.0, ge=0)
    voice_max_windows: int = Field(default=24, ge=1)
    # Same-cluster turns separated by at most this gap are joined before
    # voice windows are cut, so a breath pause inside one utterance no
    # longer truncates a window mid-word or drops its sub-minimum tail.
    voice_join_gap_s: float = Field(default=0.3, ge=0)
    # Crosstalk gate, in dBFS relative to the loudest competing mic.
    # Sign convention: a window is kept only when
    # ``own_dbfs >= max_other_dbfs + voice_crosstalk_gate_db`` at the same
    # timestamps, so a positive value (e.g. 6.0) requires the cluster's own
    # mic to be at least that many dB louder than every other decoded mic;
    # 0.0 requires own >= loudest other; a negative value relaxes that.
    # ``None`` (the default) disables the gate entirely: no golden labels
    # exist yet to validate a default threshold.
    voice_crosstalk_gate_db: float | None = None
    # Voice score calibration for the advisory identity suggester
    # (``IdentityService`` only; the Pensieve handoff keeps raw cosine).
    # ``voice_asnorm`` scores each voice candidate against an impostor
    # cohort of other people's enrolled samples and ``voice_qmf_k`` raises
    # that cluster's gate by ``k * (1 - query_quality)``. Both default off:
    # with them off, every voice score and gate is byte-identical to the
    # raw cosine and the resolved floor. AS-norm scores are z-like, not
    # cosines, so enabling it changes the scale ``match_floor`` /
    # ``match_margin`` gate against and the operator owns re-validating
    # those gates. ``voice_qmf_k`` is a monotone quality penalty, not a
    # trained calibration (no golden labels exist yet to fit one).
    voice_asnorm: bool = False
    voice_qmf_k: float = Field(default=0.0, ge=0.0)
    # SFace is bundled (permissive licence); set to None/blank to disable face
    # identity, or to "arcface" when non-commercial ArcFace weights are supplied.
    face_embed_backend: str | None = "sface"

    @field_validator("face_embed_backend", mode="before")
    @classmethod
    def _blank_face_embed_backend(cls, value: object) -> object:
        """A blank value means "not configured".

        Compose forwards ``DOSSIER_FACE_EMBED_BACKEND: "${...:-sface}"``, but an
        explicit empty value still reaches the container as ``""`` and
        disables face identity rather than selecting an empty backend name.
        """

        if isinstance(value, str):
            return value.strip() or None
        return value

    @field_validator("asr_language", mode="before")
    @classmethod
    def _auto_asr_language(cls, value: object) -> object:
        """A blank value or ``auto`` means "detect the language per episode"."""

        if isinstance(value, str):
            text = value.strip().lower()
            return text if text and text != "auto" else None
        return value

    @field_validator("asr_backend")
    @classmethod
    def _known_asr_backend(cls, value: str) -> str:
        """Validate the selected ASR backend against the live registry."""

        from app.asr.base import TRANSCRIBERS

        if value not in TRANSCRIBERS:
            names = sorted(key for key, _spec in TRANSCRIBERS.items())
            raise ValueError(f"unsupported ASR backend {value!r}; expected one of {names}")
        return value

    @field_validator("vad_backend")
    @classmethod
    def _known_vad_backend(cls, value: str) -> str:
        """Validate the selected VAD backend against the live registry."""

        from app.media.vad import VAD_BACKENDS

        if value not in VAD_BACKENDS:
            names = sorted(key for key, _spec in VAD_BACKENDS.items())
            raise ValueError(f"unsupported VAD backend {value!r}; expected one of {names}")
        return value

    # Backend artifacts. The public models default under ``models_dir``; an
    # explicit DOSSIER_*_MODEL_PATH wins. SFace is bundled; ArcFace is opt-in
    # (non-commercial), so its path has no default.
    face_model_path: Path = Path("/data/models") / YUNET_MODEL_FILENAME
    diarization_segmentation_model: Path = Path("/data/models") / DIARIZATION_SEGMENTATION_FILENAME
    diarization_embedding_model: Path = Path("/data/models") / DIARIZATION_EMBEDDING_FILENAME
    voice_model_path: Path = Path("/data/models") / DIARIZATION_EMBEDDING_FILENAME
    asd_model_path: Path = Path("/data/models") / ASD_MODEL_FILENAME
    face_embed_model_path: Path | None = Path("/data/models") / SFACE_MODEL_FILENAME
    # No default artifact: without it the VAD falls back to the energy gate.
    vad_model_path: Path | None = None
    # Local speech recognition (the ``transcribe`` task). ``faster-whisper`` is
    # the default: it loads the pinned snapshot from disk and never calls a
    # model hub. ``sherpa`` runs the sherpa-onnx whisper fallback from the three
    # ``asr_sherpa_*`` files; that backend cannot detect a language, so it needs
    # ``asr_language`` or a Hebrew show. Names are validated against the
    # TRANSCRIBERS registry at startup (see the validator below).
    asr_backend: str = Field(
        default="faster-whisper",
        json_schema_extra={"options_registry": "transcribers"},
    )
    asr_model_path: Path = Path("/data/models") / ASR_MODEL_DIRNAME
    # Selected for a Hebrew show (``Show.language == "he"``) together with
    # ``language=he``.
    asr_hebrew_model_path: Path = Path("/data/models") / ASR_HEBREW_MODEL_DIRNAME
    asr_sherpa_encoder: Path = Path("/data/models") / SHERPA_WHISPER_ENCODER_FILENAME
    asr_sherpa_decoder: Path = Path("/data/models") / SHERPA_WHISPER_DECODER_FILENAME
    asr_sherpa_tokens: Path = Path("/data/models") / SHERPA_WHISPER_TOKENS_FILENAME
    # The spoken language given to the model. ``None`` (also ``auto`` or blank)
    # lets faster-whisper detect it per episode; a Hebrew show always uses
    # ``he``. An explicit value wins for every other show language.
    asr_language: AsrLanguage | None = None
    # ``cpu`` runs the int8 model on the cpu queue. An explicit ``cuda``
    # device routes ``transcribe`` to the gpu:0 queue and runs float16
    # there, falling back loudly to cpu/int8 when no CUDA device is visible
    # to the worker. ``auto`` stays on the cpu queue but still picks CUDA
    # when one is visible.
    asr_device: str = "cpu"
    # Caption cues hold at most this many characters and stay on screen for at
    # least ``characters / asr_cps`` seconds.
    asr_max_chars_per_cue: int = Field(default=42, ge=1)
    asr_cps: float = Field(default=15.0, gt=0)

    # Face sampling and the Â§9.1 acceptance filters.
    # ``face_embed_samples`` caps how many evenly spaced crops per track
    # ``embed_faces`` embeds and quality-pools into the stored embedding.
    face_embed_samples: int = Field(default=10, ge=1)
    face_sample_every_s: float = Field(default=2.0, gt=0)
    face_max_frames: int = Field(default=40, ge=1)
    # Long episodes widen the interval instead of stopping after the intro;
    # this ceiling bounds how many frames one angle may sample.
    face_max_coverage_frames: int = Field(default=600, ge=1)
    face_score_floor: float = Field(default=0.8, ge=0.0, le=1.0)
    # Laplacian variance below this is treated as motion blur and skipped when
    # averaging a track's embedding samples.
    face_blur_min_variance: float = Field(default=30.0, ge=0.0)
    face_min_width: float = Field(default=0.03, gt=0.0, le=1.0)
    face_max_cy: float = Field(default=0.68, gt=0.0, le=1.0)
    face_min_aspect: float = Field(default=0.55, gt=0.0)
    face_max_aspect: float = Field(default=3.4, gt=0.0)

    @model_validator(mode="after")
    def _default_model_paths(self) -> Settings:
        """Rebase defaults on ``models_dir`` unless a path was set explicitly."""

        defaults = {
            "face_model_path": YUNET_MODEL_FILENAME,
            "diarization_segmentation_model": DIARIZATION_SEGMENTATION_FILENAME,
            "diarization_embedding_model": DIARIZATION_EMBEDDING_FILENAME,
            "voice_model_path": DIARIZATION_EMBEDDING_FILENAME,
            "asd_model_path": ASD_MODEL_FILENAME,
            "face_embed_model_path": SFACE_MODEL_FILENAME,
            "asr_model_path": ASR_MODEL_DIRNAME,
            "asr_hebrew_model_path": ASR_HEBREW_MODEL_DIRNAME,
            "asr_sherpa_encoder": SHERPA_WHISPER_ENCODER_FILENAME,
            "asr_sherpa_decoder": SHERPA_WHISPER_DECODER_FILENAME,
            "asr_sherpa_tokens": SHERPA_WHISPER_TOKENS_FILENAME,
        }
        for field_name, filename in defaults.items():
            if field_name not in self.model_fields_set:
                setattr(self, field_name, self.models_dir / filename)
        return self

    @model_validator(mode="after")
    def _lock_lease(self) -> Settings:
        """A heartbeat at or past the TTL would let the lease expire unseen."""

        if self.lock_heartbeat_s * 1000 >= self.lock_ttl_ms:
            raise ValueError(
                "DOSSIER_LOCK_HEARTBEAT_S must be less than "
                "DOSSIER_LOCK_TTL_MS / 1000 (the heartbeat renews the lease "
                "before it expires)"
            )
        return self

    @model_validator(mode="after")
    def _database_password_from_file(self) -> Settings:
        """Complete the DSN from a file secret (Compose mounts it at startup)."""

        if self.database_password_file is None:
            return self
        try:
            password = self.database_password_file.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise ValueError(
                f"cannot read DOSSIER_DATABASE_PASSWORD_FILE ({self.database_password_file}): {exc}"
            ) from exc
        if not password:
            raise ValueError(
                f"DOSSIER_DATABASE_PASSWORD_FILE ({self.database_password_file}) is empty"
            )

        def complete(url_text: str) -> str:
            # Per URL: inject the file password only where the URL carries
            # none. An embedded distinct password (e.g. a separate DDL
            # role's own credential) is preserved, never overwritten.
            parsed = make_url(url_text)
            if parsed.password is not None:
                return url_text
            return parsed.set(password=password).render_as_string(hide_password=False)

        self.database_url = complete(self.database_url)
        if self.migration_database_url is not None:
            # Migrations prefer the migration URL (app.checks._sync_url and
            # alembic/env.py fall back to database_url only when it is
            # unset), so the file password must complete whichever URL the
            # migration actually uses - unless that URL already embeds its
            # own password, which complete() preserves. In dev the migrate
            # service reuses the one postgres secret for both; a prod
            # override pointing DOSSIER_MIGRATION_DATABASE_URL at a separate
            # DDL role sets DOSSIER_DATABASE_PASSWORD_FILE to that role's
            # secret instead (or embeds the role password in the URL).
            self.migration_database_url = complete(self.migration_database_url)
        return self

    @model_validator(mode="after")
    def _normalize_s3_fields(self) -> Settings:
        """Trim S3 text fields; absent config is setup mode (factories close)."""

        self.s3_endpoint_url = self.s3_endpoint_url.strip()
        self.s3_bucket = self.s3_bucket.strip()
        return self

    # Matching gates. A wrong name is worse than a missed one.
    match_floor: float = Field(default=0.65, ge=0.0, le=1.0)
    match_margin: float = Field(default=0.06, ge=0.0, le=1.0)
    # Face-specific matching gates. ``None`` (the default) inherits the
    # legacy ``match_floor`` / ``match_margin`` above; that fallback is
    # temporary until a calibrated face model supplies its own measured
    # pair (and no golden labels exist yet to calibrate one).
    face_match_floor: float | None = Field(default=None, ge=0.0, le=1.0)
    face_match_margin: float | None = Field(default=None, ge=0.0, le=1.0)

    @field_validator(
        "voice_crosstalk_gate_db", "face_match_floor", "face_match_margin", mode="before"
    )
    @classmethod
    def _blank_optional_float_is_none(cls, value: object) -> object:
        """A blank value means "unset" for the optional float gates.

        Compose forwards these as ``${VAR:-}`` (their defaults are ``None``),
        so an explicit empty value must land as ``None`` -- the same
        blank-means-unset pattern as ``face_embed_backend``/``asr_language``
        -- rather than failing float parsing.
        """

        if isinstance(value, str) and not value.strip():
            return None
        return value

    # Active-speaker hysteresis.
    asd_floor: float = Field(default=0.5, ge=0.0, le=1.0)
    asd_ratio: float = Field(default=1.4, ge=1.0)
    asd_hold_s: float = Field(default=0.4, ge=0.0)
    asd_min_run_s: float = Field(default=0.3, ge=0.0)

    # Voice-activity detection. The energy fallback is adaptive by default:
    # its gate is the 10th percentile of window energy plus this margin, so a
    # noisy recording is not cut by a fixed -35 dB. Setting
    # ``vad_energy_fixed_db`` restores the legacy fixed threshold (in dBFS) and
    # wins over the adaptive floor.
    vad_energy_margin_db: float = Field(default=6.0, ge=0.0)
    vad_energy_fixed_db: float | None = None

    # Data roots. These are volume mounts in Compose, never repository paths.
    datasets_dir: Path = Path("/data/datasets")
    # Multipart uploads are staged here, then moved into datasets_dir. The
    # system temporary directory is deliberately outside the dataset volume.
    upload_dir: Path = Field(
        default_factory=lambda: Path(tempfile.gettempdir()) / "dossier-uploads"
    )
    # One multipart ingest is bounded on both axes; staging enforces them
    # before anything reaches the dataset volume. The byte cap bounds the
    # total multipart request bytes: the browser sends a whole episode
    # bundle (3 angles ~11.6 GB each + 5 mic files, ~34.8 GB measured) as
    # one request, so 64 GiB covers one measured bundle with headroom.
    upload_max_files: int = Field(default=100, ge=1)
    upload_max_bytes: int = Field(default=64 * 1024**3, ge=1)
    models_dir: Path = Path("/data/models")
    exports_dir: Path = Path("/data/exports")
    # The show-scoped resource catalog (fonts, end cards, brand, SFX). This is
    # its own data root, not a subdirectory of models_dir, so it is not part of
    # the model-path rebase.
    resources_dir: Path = Path("/data/resources")
    # Tier 2 working-set cache (Phase 4): managed masters live in the bucket
    # and subprocess consumers (FilmCraft, ffmpeg, ffprobe, OpenCV) read them
    # from this bounded local cache instead. The cache dir mirrors bucket
    # keys (`<cache>/datasets/...`, `<cache>/resources/...`), so the paths a
    # build passes to the CLI are exactly the paths a later export
    # re-materializes. Compose mounts the `workcache` volume here into the
    # worker/filmcraft services only (never the API, which streams).
    # The byte cap holds a whole large episode's pin set, sized from measured
    # bundles rather than from the upload cap: the E11 working-set pin set
    # measured 34,818,439,569 bytes (34.8 GB) and the ASD pinned subset (all
    # scored angles) ~31 GiB, both of which hard-failed the previous 32 GiB
    # cap. 64 GiB fits one maximal pin set with headroom; size the
    # `workcache` volume for the summed caps of the cache-using containers.
    storage_cache_dir: Path = Path("/data/workcache")
    storage_cache_max_bytes: int = Field(default=64 * 1024**3, ge=1)
    # TTL for presigned GET URLs minted per use by direct-from-S3 reads.
    # The URL is a bearer credential: mint it at the point of use, never
    # persist or log it, and let it expire promptly after the read. The
    # bounds mirror the S3 SigV4 presign limits (60 s floor so a URL cannot
    # expire between minting and opening; 7 days ceiling).
    storage_presigned_url_ttl_s: int = Field(default=3600, ge=60, le=604800)
    # External provider-agnostic S3 endpoint for an ``s3`` backend. The key
    # pair is stored encrypted in PostgreSQL (loaded as SecretStr, never
    # logged); explicit init kwargs are accepted for tests/seams.
    s3_endpoint_url: str = ""
    s3_bucket: str = ""
    s3_region: str = "us-east-1"
    # boto3 S3 addressing style: "path" for LAN endpoints, "virtual" for
    # AWS-style hosts, "auto" lets botocore decide.
    s3_addressing_style: Literal["path", "virtual", "auto"] = "path"
    s3_access_key: SecretStr = SecretStr("")
    s3_secret_key: SecretStr = SecretStr("")

    @field_validator("s3_access_key", "s3_secret_key", mode="before")
    @classmethod
    def _strip_s3_secret(cls, value: Any) -> Any:
        if value is None:
            return SecretStr("")
        if isinstance(value, SecretStr):
            return SecretStr(value.get_secret_value().strip())
        if isinstance(value, str):
            return SecretStr(value.strip())
        return value

    # Optional OIDC authentication gate (default OFF: disabling it leaves
    # every route/header/cookie exactly as today, DD1 LAN-direct unchanged).
    # Persisted in PostgreSQL (the client secret encrypted at rest) and
    # refreshed before the gate/routes; blank equals unset. Secrets are
    # SecretStr so repr/logs never show their values.
    oidc_enabled: bool = False
    oidc_issuer_url: str = ""
    oidc_client_id: str = ""
    oidc_client_secret: SecretStr = SecretStr("")
    oidc_redirect_uri: str = ""
    # CSV env form like trusted_hosts; blank/absent permits any authenticated
    # subject. Only groups from the validated id_token are evaluated.
    oidc_allowed_groups: Annotated[list[str], NoDecode] = Field(default_factory=list)
    # Secure cookie flag: true always sets Secure; false sets it only when
    # the request scheme is https.
    cookie_secure: bool = False

    @field_validator(
        "oidc_issuer_url",
        "oidc_client_id",
        "oidc_redirect_uri",
        mode="before",
    )
    @classmethod
    def _strip_oidc_text(cls, value: Any) -> Any:
        """Strip surrounding whitespace; blank becomes the unset empty string."""

        if value is None:
            return ""
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator("oidc_client_secret", mode="before")
    @classmethod
    def _strip_oidc_client_secret(cls, value: Any) -> Any:
        """Blank/whitespace-only secret is unset; never echo its value."""

        if value is None:
            return SecretStr("")
        if isinstance(value, SecretStr):
            return SecretStr(value.get_secret_value().strip())
        if isinstance(value, str):
            return SecretStr(value.strip())
        return value

    @field_validator("oidc_allowed_groups", mode="before")
    @classmethod
    def _oidc_allowed_groups_may_be_csv(cls, value: Any) -> Any:
        """Accept the comma-separated env form as well as a list."""

        if value is None:
            return []
        if isinstance(value, str):
            return [part.strip() for part in value.split(",") if part.strip()]
        if isinstance(value, list):
            return [part.strip() for part in value if isinstance(part, str) and part.strip()]
        return value

    @property
    def oidc_configured(self) -> bool:
        """Enabled AND the non-blank required provider fields are present.

        The client secret is optional (public PKCE clients); issuer URL,
        client id and redirect URI are required.
        """

        return bool(
            self.oidc_enabled
            and self.oidc_issuer_url.strip()
            and self.oidc_client_id.strip()
            and self.oidc_redirect_uri.strip()
        )

    @property
    def oidc_missing_settings(self) -> tuple[str, ...]:
        """Setting NAMES still missing for configured auth (never values)."""

        if not self.oidc_enabled:
            return ()
        missing: list[str] = []
        if not self.oidc_issuer_url.strip():
            missing.append("oidc_issuer_url")
        if not self.oidc_client_id.strip():
            missing.append("oidc_client_id")
        if not self.oidc_redirect_uri.strip():
            missing.append("oidc_redirect_uri")
        return tuple(missing)

    @property
    def auth_enabled(self) -> bool:
        """True whenever OIDC auth is explicitly enabled (even misconfigured)."""

        return bool(self.oidc_enabled)

    @property
    def auth_misconfigured(self) -> bool:
        """Enabled but incomplete: the gate fails closed with 503."""

        return bool(self.oidc_enabled and not self.oidc_configured)

    resources_max_bytes: int = Field(default=536_870_912, ge=1)
    resources_max_per_show: int = Field(default=200, ge=1)
    resources_gc_grace_days: int = Field(default=7, ge=0)
    # Published exports (media + sidecar) older than this are removed by the
    # gc_exports sweep. 0 keeps every export.
    exports_retention_days: int = Field(default=30, ge=0)
    # Speaker audio is cached here because the original container may be on a
    # slow or metered network mount.
    audio_cache: bool = True


# Derive the persisted runtime field set from the Settings model so every
# future UI-owned field is captured automatically; only the explicit
# bootstrap allowlist and encrypted secret fields are excluded.
PERSISTED_FIELDS = frozenset(
    name
    for name in Settings.model_fields
    if name not in BOOTSTRAP_ONLY_FIELDS and name not in PERSISTED_SECRET_FIELDS
)
PERSISTED_ALL_FIELDS = PERSISTED_FIELDS | PERSISTED_SECRET_FIELDS

settings = Settings()
