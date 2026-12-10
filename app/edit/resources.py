"""Active show-resource selection for the finish passes.

The catalog is per show and ships no defaults: only active rows are considered,
a single-use kind is picked deterministically by ``(name, id)``, and every chosen
blob must resolve under the resources root. Archived rows are never picked.

This module works on plain :class:`ResourceRecord` copies, so the caller (a
service) owns the database read and the selection stays pure and testable.
Nothing here records a storage path in the selection's manifest records: only
the catalog id, kind, name and content hash leave the selector.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import UUID

from app.media.storage import resolve_under

# The kinds the finish passes consume. ``sfx`` is the only repeatable one.
SINGLE_KINDS: tuple[str, ...] = ("font", "end_card", "brand")
SFX_KIND = "sfx"
RESOURCE_KINDS: tuple[str, ...] = (*SINGLE_KINDS, SFX_KIND)


@dataclass(frozen=True, slots=True)
class ResourceRecord:
    """A plain copy of one ``show_resource`` row, kept after the read phase."""

    id: UUID
    kind: str
    name: str
    sha256: str
    storage_path: str
    mime: str
    details: Mapping[str, Any] = field(default_factory=dict)
    archived: bool = False


@dataclass(frozen=True, slots=True)
class SelectedResource:
    """One active resource and its resolved blob."""

    record: ResourceRecord
    path: Path

    def manifest_record(self) -> dict[str, str]:
        """Only catalog identity and the content hash: never a path."""

        return {
            "id": str(self.record.id),
            "kind": self.record.kind,
            "name": self.record.name,
            "sha256": self.record.sha256,
        }


@dataclass(frozen=True, slots=True)
class ResourceSelection:
    """The active resources one build may use (any of them may be absent)."""

    font: SelectedResource | None = None
    end_card: SelectedResource | None = None
    brand: SelectedResource | None = None
    sfx: tuple[SelectedResource, ...] = ()
    warnings: tuple[str, ...] = ()
    # An active end card whose blob is unreadable: the build must not silently
    # end without the asset the show explicitly selected.
    missing_end_card: bool = False

    def manifest_records(self) -> list[dict[str, str]]:
        """Every selected resource as id/kind/name/sha256, in a stable order."""

        selected: list[SelectedResource] = [
            resource
            for resource in (self.font, self.end_card, self.brand)
            if resource is not None
        ]
        selected.extend(self.sfx)
        return [resource.manifest_record() for resource in selected]


def select_resources(
    records: Sequence[ResourceRecord],
    *,
    resources_dir: Path,
    resolved_paths: Mapping[UUID, Path] | None = None,
) -> ResourceSelection:
    """Pick the active catalog rows the finish passes use.

    Multiple active rows of a single-use kind are possible only if the upload
    service's partial unique index was bypassed; the first by ``(name, id)``
    wins and the ambiguity is recorded as a warning. A row whose blob cannot be
    resolved is skipped with a warning, except an end card, which sets
    :attr:`ResourceSelection.missing_end_card`.

    ``resolved_paths`` (Phase 4) supplies caller-resolved blob locations -
    working-set cache paths for bucket resources - keyed by row id; a row
    absent from the mapping is unresolved. ``None`` keeps the local
    resources-dir resolution exactly as before.
    """

    warnings: list[str] = []
    active: dict[str, list[ResourceRecord]] = {kind: [] for kind in RESOURCE_KINDS}
    for record in records:
        if record.archived or record.kind not in active:
            continue
        active[record.kind].append(record)
    for rows in active.values():
        rows.sort(key=lambda record: (record.name.casefold(), str(record.id)))

    chosen: dict[str, SelectedResource] = {}
    sfx: list[SelectedResource] = []
    missing_end_card = False
    for kind in RESOURCE_KINDS:
        rows = active[kind]
        if not rows:
            continue
        if kind == SFX_KIND:
            for row in rows:
                selected = _resolve(row, resources_dir, resolved_paths, warnings)
                if selected is not None:
                    sfx.append(selected)
            continue
        if len(rows) > 1:
            warnings.append(
                f"multiple active {kind} resources; using {rows[0].name!r}"
            )
        selected = _resolve(rows[0], resources_dir, resolved_paths, warnings)
        if selected is not None:
            chosen[kind] = selected
        elif kind == "end_card":
            missing_end_card = True

    if not chosen and not sfx and not missing_end_card:
        warnings.append("no active show resources; resource passes skipped")
    return ResourceSelection(
        font=chosen.get("font"),
        end_card=chosen.get("end_card"),
        brand=chosen.get("brand"),
        sfx=tuple(sfx),
        warnings=tuple(warnings),
        missing_end_card=missing_end_card,
    )


def _resolve(
    record: ResourceRecord,
    resources_dir: Path,
    resolved_paths: Mapping[UUID, Path] | None,
    warnings: list[str],
) -> SelectedResource | None:
    """The blob behind one row, or a warning when it cannot be read."""

    if resolved_paths is not None:
        path = resolved_paths.get(record.id)
        if path is None or not path.is_file():
            warnings.append(
                f"the {record.kind} resource {record.name!r} has no readable file"
            )
            return None
        return SelectedResource(record=record, path=path)
    try:
        path = resolve_under(resources_dir, record.storage_path)
    except ValueError:
        warnings.append(
            f"the stored path of the {record.kind} resource {record.name!r} is invalid"
        )
        return None
    if not path.is_file():
        warnings.append(
            f"the {record.kind} resource {record.name!r} has no readable file"
        )
        return None
    return SelectedResource(record=record, path=path)


__all__ = [
    "RESOURCE_KINDS",
    "SFX_KIND",
    "SINGLE_KINDS",
    "ResourceRecord",
    "ResourceSelection",
    "SelectedResource",
    "select_resources",
]
