"""Spec-carrying plugin catalog: frozen, metadata-rich registry entries.

This module is the generic half of the composition-root pattern. The
existing app.core.registry.Registry stays exactly as it is (it stores bare
callables/classes); a PluginCatalog stores a frozen PluginSpec per key,
carrying the metadata today's scattered tables encode implicitly: routing
resources, retry, idempotency, cancellation, failure policy and provenance.

Semantics are deliberately honest about current reality:

- Job/task keys are persisted strings (the job.kind column). A spec key is
  never renamed; version versions the spec's semantics only. There is no
  job.version column and no mid-process version switching.
- Cancellation is db_cas_best_effort_abort: the cancel endpoint
  compare-and-sets the Postgres row and asks arq to abort; no cooperative
  cancellation token reaches model code, so no spec may advertise one.
- Retry defaults to max_tries=1 with redrive="operator", matching every
  currently registered task (see app/queue/tasks.py).

PluginCatalog.create()/create_spec() is the single construction seam for
provider, VAD and task handlers: worker wrappers and queue adapters resolve
through the composed task catalog (with the same live-registry create_spec
fallback as providers for entries added after the first-build snapshot), and
config_model validation runs before any factory is called whenever a spec
declares one. The catalog is also consulted at startup validation/freeze and
in queue_for routing.
"""

from __future__ import annotations

from collections.abc import Callable, ItemsView, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from app.core.registry import (
    DuplicateRegistration,
    RegistryError,
    UnknownRegistration,
)

__all__ = [
    "CANCELLATION_DB_CAS_BEST_EFFORT_ABORT",
    "PluginCatalog",
    "PluginSpec",
    "Provenance",
    "RegistryError",
    "ResourcePolicy",
    "RetryPolicy",
]

#: The only cancellation policy any current plugin can honestly claim.
CANCELLATION_DB_CAS_BEST_EFFORT_ABORT = "db_cas_best_effort_abort"

#: Redrive actor for the current operator-driven retry reality.
REDRIVE_OPERATOR = "operator"


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Retry budget for one plugin execution.

    max_tries mirrors today's arq max_tries (1 for every registered task).
    redrive names who retries a dead attempt: an operator re-POSTing or
    reconciling, never an automatic in-process loop.
    """

    max_tries: int = 1
    redrive: str = REDRIVE_OPERATOR

    def __post_init__(self) -> None:
        if self.max_tries < 1:
            raise RegistryError(f"retry max_tries must be >= 1, got {self.max_tries!r}")


@dataclass(frozen=True, slots=True)
class ResourcePolicy:
    """Where and how long a plugin runs.

    queue/timeout_s/keep_result_s are copied from the task's TaskSpec at
    composition time. device_setting is the Settings field that selects
    the compute device (today's _DEVICE_KINDS) and device_policy how
    routing consults it: "unconditional" (ASD kinds, routed regardless of
    route_by_device), "transcribe_cuda" (the always-on faster-whisper CUDA
    check) or "route_by_device" (only when the experiment flag is on).
    None means the registered queue is the routing.
    """

    queue: str | None = None
    timeout_s: int | None = None
    keep_result_s: int | None = None
    device_setting: str | None = None
    device_policy: str | None = None


@dataclass(frozen=True, slots=True)
class Provenance:
    """Where a spec's metadata came from and what its output feeds.

    fingerprint_version versions the input-hash fingerprint semantics
    (today: the single stable input_hash recipe, "1"). backend_setting is
    the Settings field selecting the backend (or device) this spec depends
    on. output_dimension is the ORM Vector width for embedders. frontend
    names the feature front end where one is documented (embedding
    backends), else None.
    Not the face class raw output_dimension; see app.embed.face.FACE_EMBED_OUTPUT_DIMENSIONS.
    """

    fingerprint_version: str | None = None
    backend_setting: str | None = None
    output_dimension: int | None = None
    frontend: str | None = None


@dataclass(frozen=True, slots=True)
class PluginSpec:
    """One frozen, spec-carrying registry entry.

    key is the persisted/registered identity (a job kind string or a
    backend registry key) and never changes. version/api_version version
    the spec's semantics and the spec shape respectively; they are not
    persisted on jobs. factory is the callable/class the existing
    registries already hold. capabilities/settings_fields are tuples so
    the frozen spec stays hashable and immutable.
    """

    key: str
    category: str
    version: str = "1"
    api_version: str = "1"
    factory: Callable[..., Any] | None = None
    capabilities: tuple[str, ...] = ()
    settings_fields: tuple[str, ...] = ()
    config_model: type[Any] | None = None
    resources: ResourcePolicy = field(default_factory=ResourcePolicy)
    retry: RetryPolicy = field(default_factory=RetryPolicy)
    idempotency: str = "succeeded_is_final"
    cancellation: str = CANCELLATION_DB_CAS_BEST_EFFORT_ABORT
    failure: str = "fail_fast"
    # Exporter metadata: purpose names the consent purpose the implementation
    # gates on; requires_cleared states that the implementation fail-closes
    # without active consent/clearance. These fields NEVER grant consent or
    # replace the in-implementation gates - they are descriptive only, and
    # code must not consult them to bypass a consent check.
    purpose: str | None = None
    requires_cleared: bool = False
    provenance: Provenance = field(default_factory=Provenance)

    def __post_init__(self) -> None:
        if not self.key:
            raise RegistryError("plugin spec key must be non-empty")
        if not self.category:
            raise RegistryError(f"plugin spec {self.key!r} category must be non-empty")
        object.__setattr__(self, "capabilities", tuple(self.capabilities))
        object.__setattr__(self, "settings_fields", tuple(self.settings_fields))


class PluginCatalog:
    """A duplicate-safe catalog of PluginSpec keyed by spec key.

    Mirrors app.core.registry.Registry freeze/thaw semantics: registration
    is append-only, duplicates fail, production freezes the catalog at
    startup, and tests may use thawed() to add temporarily and restore the
    previous frozen state on exit.
    """

    def __init__(self, name: str) -> None:
        self._name = name
        self._specs: dict[str, PluginSpec] = {}
        self._frozen = False

    @property
    def name(self) -> str:
        return self._name

    @property
    def frozen(self) -> bool:
        return self._frozen

    def add(self, key_or_spec: str | PluginSpec, spec: PluginSpec | None = None) -> PluginSpec:
        """Add spec under its key (or under key when both are given)."""

        if isinstance(key_or_spec, PluginSpec):
            if spec is not None:
                raise RegistryError(f"{self._name}: add() got a spec and a spec argument")
            item = key_or_spec
            key = item.key
        elif isinstance(key_or_spec, str) and spec is not None:
            item = spec
            key = key_or_spec
            if item.key != key:
                raise RegistryError(
                    f"{self._name}: key {key!r} does not match spec key {item.key!r}"
                )
        else:
            raise RegistryError(f"{self._name}: add() expects a PluginSpec")
        if self._frozen:
            raise RegistryError(f"{self._name}: frozen; cannot add {key!r}")
        if key in self._specs:
            raise DuplicateRegistration(f"{self._name}: duplicate key {key!r}")
        self._specs[key] = item
        return item

    def get(self, key: str) -> PluginSpec:
        try:
            return self._specs[key]
        except KeyError:
            raise UnknownRegistration(f"{self._name}: unknown key {key!r}") from None

    def try_get(self, key: str) -> PluginSpec | None:
        return self._specs.get(key)

    def create(self, key: str, /, *args: Any, config: Any = None, **kwargs: Any) -> Any:
        """Build the plugin for key through its spec factory.

        When the spec declares a config_model, config (a mapping, a model
        instance, or a model_validate-able object) or the keyword arguments
        are validated through it first; a validation failure raises before
        the factory runs. A validated config built from keyword arguments
        is passed positionally and the keywords are not forwarded twice.
        Without a config model the factory receives the arguments unchanged
        (config= is forwarded as a keyword).
        """

        return self.create_spec(self.get(key), *args, config=config, **kwargs)

    def create_spec(
        self, spec: PluginSpec, /, *args: Any, config: Any = None, **kwargs: Any
    ) -> Any:
        """Build one spec through the same validation/construction seam.

        ``create()`` resolves a registered key first; this method also serves
        specs derived on demand from a live registry entry added after the
        first-build-wins catalog snapshot. Validation semantics are identical
        to :meth:`create`.
        """

        if spec.factory is None:
            raise RegistryError(f"{self._name}: plugin {spec.key!r} has no factory")
        if spec.config_model is None:
            if config is not None:
                kwargs.setdefault("config", config)
            return spec.factory(*args, **kwargs)
        model = spec.config_model
        validated: Any = None
        if isinstance(config, model):
            validated = config
        elif isinstance(config, Mapping):
            validated = model(**dict(config))
        elif config is not None:
            validate = getattr(model, "model_validate", None)
            validated = validate(config) if validate is not None else model(config)
        elif kwargs:
            validated = model(**kwargs)
            kwargs = {}
        if validated is not None:
            return spec.factory(validated, *args, **kwargs)
        return spec.factory(*args, **kwargs)

    def keys(self) -> tuple[str, ...]:
        return tuple(self._specs)

    def items(self) -> ItemsView[str, PluginSpec]:
        return self._specs.items()

    def freeze(self) -> None:
        self._frozen = True

    @contextmanager
    def thawed(self) -> Iterator[PluginCatalog]:
        previous = self._frozen
        self._frozen = False
        try:
            yield self
        finally:
            self._frozen = previous

    def __contains__(self, key: object) -> bool:
        return key in self._specs

    def __len__(self) -> int:
        return len(self._specs)

    def __iter__(self) -> Iterator[str]:
        return iter(self._specs)
