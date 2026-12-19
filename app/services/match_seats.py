"""Derived-seat reconciliation for MatchService.

Stage collaborator of the MatchService facade (app.services.matches). Locks
only the trigger episode, exactly as before (see _apply_derived_seats).
"""

from __future__ import annotations

import logging
import math
import statistics
from collections import defaultdict
from typing import Any, cast
from uuid import UUID

from app.core.exceptions import (
    InvalidOperationError,
)
from app.models.episode import Episode
from app.models.face_track import FaceTrack
from app.models.seat import Seat
from app.repositories.episode import EpisodeRepository
from app.repositories.person import (
    SeatRepository,
)
from app.repositories.unit_of_work import UnitOfWork
from app.services.match_dtos import (
    DerivedSeat,
    DerivedSeatRemoved,
    DeriveSeatsResult,
)
from app.services.match_reads import MatchReads, _FaceGrouping, _float_or_none
from app.services.match_reads import (
    missing_evidence as missing_evidence,
)
from app.services.match_write import MatchWrite

logger = logging.getLogger("dossier.matches")

# Seat-cascade episode enumeration: page size mirrors the repository
# default; the cap (100 pages = 10,000 episodes) bounds the loop
# provably and fails loudly instead of truncating the desired set.
_SHOW_EPISODE_PAGE_SIZE = 100
_SHOW_EPISODE_MAX_PAGES = 100


class MatchSeats:
    """Stage collaborator of MatchService."""

    def __init__(self, uow: UnitOfWork, *, reads: MatchReads, write: MatchWrite) -> None:
        self._uow = uow
        self._reads = reads
        self._write = write

    def _desired_seats_from_grouping(
        self, grouping: _FaceGrouping
    ) -> dict[tuple[UUID, str], tuple[float, float, float, int]]:
        """Desired derived seats from one episode grouping's confirmed clusters."""

        samples: dict[tuple[UUID, str], list[tuple[float, float]]] = defaultdict(list)
        for _key, group in grouping.groups:
            overview = self._reads._cluster_overview(grouping, group)
            if not overview.confirmed or overview.person_id is None:
                continue
            for track in group:
                row = grouping.track_rows[track.id]
                samples[(overview.person_id, track.source_key)].extend(_detection_points(row))
        desired: dict[tuple[UUID, str], tuple[float, float, float, int]] = {}
        for key, points in samples.items():
            if not points:
                continue
            cx = statistics.median(p[0] for p in points)
            cy = statistics.median(p[1] for p in points)
            within = sum(1 for px, py in points if math.hypot(px - cx, py - cy) <= 0.15) / len(
                points
            )
            confidence = round(min(1.0, max(0.0, within * min(1.0, len(points) / 50.0))), 4)
            desired[key] = (float(cx), float(cy), float(confidence), len(points))
        return desired

    async def _all_show_episodes(self, show_id: UUID) -> list[Episode]:
        """Every episode of a show via bounded offset pagination.

        `EpisodeRepository.list_for_show` orders by (created_at desc,
        id desc) — a total order — so pages are stable. The loop is
        hard-capped and RAISES beyond the cap instead of silently
        truncating: a truncated union could delete seats another
        episode still derives. Duplicate ids across pages are dropped;
        a repository that keeps returning the same page stalls the
        offset and exits through the same loud cap, never an infinite
        loop. Other callers keep the repository default page size.
        """

        repo = self._uow.repo(EpisodeRepository)
        episodes: list[Episode] = []
        seen: set[UUID] = set()
        for _page in range(_SHOW_EPISODE_MAX_PAGES):
            batch = await repo.list_for_show(
                show_id, limit=_SHOW_EPISODE_PAGE_SIZE, offset=len(episodes)
            )
            for episode in batch:
                if episode.id not in seen:
                    seen.add(episode.id)
                    episodes.append(episode)
            if len(batch) < _SHOW_EPISODE_PAGE_SIZE:
                return episodes
        raise InvalidOperationError(
            f"show {show_id} exceeds the "
            f"{_SHOW_EPISODE_PAGE_SIZE * _SHOW_EPISODE_MAX_PAGES}-episode "
            "seat-cascade cap; refusing to reconcile seats against a "
            "truncated episode list"
        )

    async def _apply_derived_seats(
        self, episode: Episode, grouping: _FaceGrouping
    ) -> tuple[tuple[DerivedSeat, ...], tuple[DerivedSeatRemoved, ...]]:
        """Reconcile derived seats with confirmed assignments (lock held).

        Desired seats are the UNION over every episode of the show:
        the seat PK is (person, camera) with no episode dimension, so a
        seat must survive while ANY episode's current confirmed
        assignment still derives it (a per-episode desired set would
        delete other episodes' live seats on every cascade here). Cost
        is accepted linear in show size: one grouping per episode per
        cascade. Locking note: the union read runs under the TRIGGER
        episode's lock only (a show-scoped lock would invert lock
        ordering against paths that lock the episode first, for a
        self-healing transient): a derivation committed by another
        episode after this snapshot can still be deleted here, but
        the next cascade re-derives it, and the error direction is a
        transiently missing seat (program fallback in the rough cut),
        never a seat persisting for a revoked assignment. Derived
        rows desired by no episode are deleted (revocation/
        reassignment cascade), desired derived rows are upserted, and
        manual rows are never touched: an operator adjustment
        survives both re-derivation and cascade, and wins over a
        derived seat for the same (person, camera). Callers own the
        transaction and episode lock.
        """

        seats_repo = self._uow.repo(SeatRepository)
        desired = self._desired_seats_from_grouping(grouping)
        episodes = await self._all_show_episodes(episode.show_id)
        for other in episodes:
            if other.id == episode.id:
                continue
            other_grouping = await self._reads._face_grouping(other)
            for key, value in self._desired_seats_from_grouping(other_grouping).items():
                desired.setdefault(key, value)
        existing = {
            (seat.person_id, seat.camera_key): seat
            for seat in await seats_repo.list_for_show(episode.show_id)
        }
        written: list[DerivedSeat] = []
        removed: list[DerivedSeatRemoved] = []
        for (person_id, camera_key), seat in sorted(
            existing.items(), key=lambda item: (str(item[0][0]), item[0][1])
        ):
            if seat.origin == "manual":
                continue
            if (person_id, camera_key) not in desired:
                await seats_repo.delete(seat)
                removed.append(
                    DerivedSeatRemoved(
                        person_id=person_id,
                        person_name=grouping.people_names.get(person_id, ""),
                        camera_key=camera_key,
                    )
                )
        for (person_id, camera_key), (cx, cy, confidence, count) in sorted(
            desired.items(), key=lambda item: (str(item[0][0]), item[0][1])
        ):
            current = existing.get((person_id, camera_key))
            if current is not None and current.origin == "manual":
                continue
            if current is None:
                await seats_repo.add(
                    Seat(
                        person_id=person_id,
                        camera_key=camera_key,
                        cx=cx,
                        cy=cy,
                        confidence=confidence,
                        origin="derived",
                    )
                )
                created = True
            else:
                assert current is not None
                current.cx = cx
                current.cy = cy
                current.confidence = confidence
                created = False
            written.append(
                DerivedSeat(
                    person_id=person_id,
                    person_name=grouping.people_names.get(person_id, ""),
                    camera_key=camera_key,
                    cx=cx,
                    cy=cy,
                    confidence=confidence,
                    samples=count,
                    created=created,
                )
            )
        await self._uow.session.flush()
        written.sort(key=lambda s: (s.person_name, s.camera_key))
        removed.sort(key=lambda s: (s.person_name, s.camera_key))
        return tuple(written), tuple(removed)

    async def derive_seats(self, episode_id: UUID) -> DeriveSeatsResult:
        """Reconcile one seat per (person, camera) from confirmed clusters.

        Centres are medians over pooled per-detection face-box centres of
        the person's confirmed clusters on that camera (falling back to
        the representative track centre when a track carries no
        detections), so a sparse stray track cannot drag a seat. Confidence
        is the fraction of pooled detections within 0.15 (normalised) of
        the median, scaled by coverage ``min(1, n/50)``. Derived seats
        whose source assignments changed or disappeared are deleted;
        manual seats are never deleted or overwritten. Derivation is
        idempotent and is the write path that replaces the unreachable
        manual seat creation. The same reconciliation runs inside the
        assignment write paths (stamp/withdraw/enrol/auto-assign/
        exclude), so a revoked assignment's derived seat does not linger
        for the rough-cut builder to read.
        """

        async with (
            self._write.conflict_on_retryable(
                "face clusters were updated concurrently; retry the operation"
            ),
            self._uow.transaction(),
        ):
            episode = await self._write._lock_episode(episode_id)
            grouping = await self._reads._face_grouping(episode)
            seats, removed = await self._apply_derived_seats(episode, grouping)
            return DeriveSeatsResult(seats=seats, removed=removed)


def _detection_points(row: FaceTrack) -> list[tuple[float, float]]:
    """Per-detection box centres of a track, else its representative centre."""
    points: list[tuple[float, float]] = []
    for detection in row.detections or []:
        if not isinstance(detection, dict):
            continue
        cx = _float_or_none(detection.get("cx"))
        cy = _float_or_none(detection.get("cy"))
        if cx is not None and cy is not None:
            points.append((cx, cy))
    if points:
        return points
    return [(float(cast(Any, row.cx)), float(cast(Any, row.cy)))]
