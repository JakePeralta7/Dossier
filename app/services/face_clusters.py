"""Cross-camera face identity clustering over face tracks (pure).

Precision-first constrained agglomeration: average linkage (UPGMA) on cosine
similarity over pooled track embeddings, hard cannot-links for tracks of one
source detected at a shared sampled timestamp, operator merges pre-merged as
must-link chunklets, operator splits (different operator labels) cannot-link
to each other, a complete-link guard (``min_pair_cos``), and a margin rule
against the runner-up merge. Nothing here fabricates confidence: pairs below
the auto bar simply stay separate groups, and the caller surfaces them as
ranked suggestions instead.

Deterministic by construction: tracks are canonically ordered first, every
merge choice uses a total-order key, and the whole run recomputes from the
pairwise matrix on every call (n is tiny). Embeddings are inputs only; no
vector ever leaves through a result — groups carry track ids and scores.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from uuid import UUID


@dataclass(frozen=True, slots=True)
class FaceClusterTrack:
    """One face track reduced to what identity clustering needs."""

    id: UUID
    source_id: UUID
    source_key: str
    start_s: float
    end_s: float
    cx: float
    cy: float
    quality: float
    embedding: tuple[float, ...] | None
    timestamps: frozenset[float] = field(default_factory=frozenset)
    operator_cluster: str | None = None

    @property
    def canonical_key(self) -> tuple[str, float, float, str]:
        return (self.source_key, self.start_s, self.cx, str(self.id))


@dataclass(frozen=True, slots=True)
class FaceClustering:
    """One clustering run: groups of tracks plus surfaced conflicts."""

    groups: tuple[tuple[FaceClusterTrack, ...], ...]
    conflicts: tuple[tuple[UUID, UUID], ...] = ()


def unit_vector(embedding: Sequence[float] | None) -> tuple[float, ...] | None:
    """L2-normalised copy, or ``None`` when missing, zero or non-finite."""

    if not embedding:
        return None
    values = [float(value) for value in embedding]
    if any(not math.isfinite(value) for value in values):
        return None
    norm = math.sqrt(sum(value * value for value in values))
    if norm == 0.0 or not math.isfinite(norm):
        return None
    return tuple(value / norm for value in values)


def cannot_link(left: FaceClusterTrack, right: FaceClusterTrack) -> bool:
    """Same source and detected at a shared sampled timestamp: two faces.

    Tracks recorded before per-detection timestamps existed carry no
    timestamps; for those the conservative hull-overlap test stands in.
    """

    if left.source_id != right.source_id:
        return False
    if left.timestamps and right.timestamps:
        return not left.timestamps.isdisjoint(right.timestamps)
    return left.start_s <= right.end_s and right.start_s <= left.end_s


def _cosine(
    left: tuple[float, ...], right: tuple[float, ...]
) -> float | None:
    if len(left) != len(right):
        return None
    return sum(a * b for a, b in zip(left, right, strict=True))


def pair_scores(
    left: Sequence[FaceClusterTrack], right: Sequence[FaceClusterTrack]
) -> tuple[float, float] | None:
    """``(avg_cos, min_cos)`` over cross pairs, or ``None`` when unscoreable.

    Every cross pair must carry a usable embedding of matching width; a
    cluster containing an embedding-less track is never scored (and therefore
    never auto-merged), matching the provenance gate in the caller.
    """

    scores: list[float] = []
    for a in left:
        a_unit = unit_vector(a.embedding)
        if a_unit is None:
            return None
        for b in right:
            b_unit = unit_vector(b.embedding)
            if b_unit is None:
                return None
            score = _cosine(a_unit, b_unit)
            if score is None:
                return None
            scores.append(score)
    if not scores:
        return None
    return (sum(scores) / len(scores), min(scores))


def _clusters_cannot_link(
    left: Sequence[FaceClusterTrack], right: Sequence[FaceClusterTrack]
) -> bool:
    return any(cannot_link(a, b) for a in left for b in right)


def _operator_separated(
    left: Sequence[FaceClusterTrack], right: Sequence[FaceClusterTrack]
) -> bool:
    """Both sides carry operator labels and the label sets are disjoint."""

    left_labels = {t.operator_cluster for t in left if t.operator_cluster}
    right_labels = {t.operator_cluster for t in right if t.operator_cluster}
    return bool(left_labels) and bool(right_labels) and left_labels.isdisjoint(right_labels)


def compute_face_clusters(
    tracks: Sequence[FaceClusterTrack],
    *,
    t_avg: float,
    t_min: float,
    margin: float,
) -> FaceClustering:
    """Group ``tracks`` into identity clusters under the precision policy."""

    ordered = sorted(tracks, key=lambda track: track.canonical_key)

    # Operator merges first: tracks sharing an operator label form a
    # must-link chunklet, unless the chunklet contradicts a hard cannot-link
    # (surfaced as a conflict and broken back into singletons).
    clusters: list[tuple[FaceClusterTrack, ...]] = []
    conflicts: list[tuple[UUID, UUID]] = []
    labelled: dict[str, list[FaceClusterTrack]] = {}
    for track in ordered:
        if track.operator_cluster:
            labelled.setdefault(track.operator_cluster, []).append(track)
        else:
            clusters.append((track,))
    for members in labelled.values():
        bad = [
            (a.id, b.id)
            for index, a in enumerate(members)
            for b in members[index + 1 :]
            if cannot_link(a, b)
        ]
        if bad:
            conflicts.extend(sorted(bad, key=lambda pair: (str(pair[0]), str(pair[1]))))
            clusters.extend((track,) for track in members)
        else:
            clusters.append(tuple(members))

    def eligible_pairs() -> list[tuple[float, float, int, int]]:
        pairs: list[tuple[float, float, int, int]] = []
        for left_index in range(len(clusters)):
            for right_index in range(left_index + 1, len(clusters)):
                left, right = clusters[left_index], clusters[right_index]
                if _clusters_cannot_link(left, right):
                    continue
                if _operator_separated(left, right):
                    continue
                scores = pair_scores(left, right)
                if scores is None:
                    continue
                pairs.append((scores[0], scores[1], left_index, right_index))
        return pairs

    while True:
        pairs = eligible_pairs()
        if not pairs:
            break

        def sort_key(pair: tuple[float, float, int, int]) -> tuple:
            avg, minimum, left_index, right_index = pair
            left_keys = tuple(t.canonical_key for t in clusters[left_index])
            right_keys = tuple(t.canonical_key for t in clusters[right_index])
            return (-avg, -minimum, left_keys, right_keys)

        pairs.sort(key=sort_key)
        avg, minimum, left_index, right_index = pairs[0]
        if avg < t_avg or minimum < t_min:
            break
        runner_up = max(
            (
                other_avg
                for other_avg, _minimum, other_left, other_right in pairs[1:]
                if other_left in (left_index, right_index)
                or other_right in (left_index, right_index)
            ),
            default=None,
        )
        if runner_up is not None and avg - runner_up < margin:
            break
        clusters[left_index] = clusters[left_index] + clusters[right_index]
        del clusters[right_index]

    # Groups in canonical order of their first member, members canonical too.
    groups = tuple(
        tuple(sorted(group, key=lambda track: track.canonical_key))
        for group in sorted(
            clusters,
            key=lambda group: min(t.canonical_key for t in group),
        )
    )
    return FaceClustering(groups=groups, conflicts=tuple(conflicts))


__all__ = [
    "FaceClusterTrack",
    "FaceClustering",
    "cannot_link",
    "compute_face_clusters",
    "pair_scores",
    "unit_vector",
]
