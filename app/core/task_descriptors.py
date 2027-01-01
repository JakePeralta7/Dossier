"""Dependency-free declarative descriptors for analysis-chain stages.

The six analysis-chain stages are one ordered table: each descriptor owns the
persisted stage key, its chain position, the best-effort/fatal failure policy,
the segment end that drives root progress, and the gates that decide whether
the stage belongs in a chain. ``app.services.jobs_validation`` derives its
legacy ``ANALYSIS_STAGES``/``_ANALYSIS_STAGE_MAP`` views from this table and
``JobsChain._resolve_chain_stages`` delegates to :func:`select_chain_stage_kinds`,
so stage order and gating have a single source without changing persisted keys
or job params.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "CHAIN_STAGE_DESCRIPTORS",
    "ChainStageDescriptor",
    "select_chain_stage_kinds",
]

#: Gate names accepted by ``ChainStageDescriptor.gates``. They mirror the
#: keyword arguments of :func:`select_chain_stage_kinds`.
_CHAIN_GATES = frozenset({"has_angles", "face_identity", "asd_enabled"})


@dataclass(frozen=True, slots=True)
class ChainStageDescriptor:
    """One ordered analysis-chain stage and its chain policy."""

    key: str
    order: int
    best_effort: bool
    segment_end: float
    gates: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if not self.key:
            raise ValueError("chain stage key must be non-empty")
        if self.order < 0:
            raise ValueError(f"chain stage {self.key!r} order must be >= 0")
        normalized = frozenset(self.gates)
        unknown = normalized - _CHAIN_GATES
        if unknown:
            raise ValueError(f"chain stage {self.key!r} has unknown gates {sorted(unknown)}")
        object.__setattr__(self, "gates", normalized)


CHAIN_STAGE_DESCRIPTORS: tuple[ChainStageDescriptor, ...] = (
    ChainStageDescriptor(
        key="detect_faces",
        order=0,
        best_effort=False,
        segment_end=0.25,
        gates=frozenset({"has_angles"}),
    ),
    ChainStageDescriptor(
        key="embed_faces",
        order=1,
        best_effort=True,
        segment_end=0.40,
        gates=frozenset({"has_angles", "face_identity"}),
    ),
    ChainStageDescriptor(
        key="diarize_episode",
        order=2,
        best_effort=False,
        segment_end=0.62,
        gates=frozenset(),
    ),
    ChainStageDescriptor(
        key="embed_voices",
        order=3,
        best_effort=False,
        segment_end=0.95,
        gates=frozenset(),
    ),
    ChainStageDescriptor(
        key="detect_asd_program",
        order=4,
        best_effort=True,
        segment_end=0.9633,
        gates=frozenset({"has_angles", "asd_enabled"}),
    ),
    ChainStageDescriptor(
        key="detect_asd_others",
        order=5,
        best_effort=False,
        segment_end=0.99,
        gates=frozenset({"has_angles", "asd_enabled"}),
    ),
)


def select_chain_stage_kinds(
    *,
    has_angles: bool,
    face_identity: bool,
    asd_enabled: bool,
) -> tuple[str, ...]:
    """Ordered stage kinds whose gates are all satisfied.

    Face stages need angles; ``embed_faces`` additionally needs a configured
    face-identity backend + artifact (the old gate also required detected
    tracks, unknowable at creation; ``embed_faces`` over zero tracks is a
    no-op). ASD stages need the resolved ``include_asd`` and angles; the old
    gate also required turns, which a fresh episode does not have until
    diarize runs, so gating on existing turns would drop ASD forever - the
    program pass over zero turns publishes and fuses harmlessly.
    """

    active_gates = {
        name
        for name, enabled in (
            ("has_angles", has_angles),
            ("face_identity", face_identity),
            ("asd_enabled", asd_enabled),
        )
        if enabled
    }
    return tuple(
        stage.key
        for stage in sorted(CHAIN_STAGE_DESCRIPTORS, key=lambda descriptor: descriptor.order)
        if stage.gates <= active_gates
    )
