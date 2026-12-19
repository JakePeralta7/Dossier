"""Auto-assign calibration and runs for MatchService.

Stage collaborator of the MatchService facade (app.services.matches).
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import replace
from typing import Any, cast
from uuid import UUID

from app.core.exceptions import (
    InvalidOperationError,
)
from app.models.face_identity_match import FaceIdentityMatch
from app.models.faceprint import Faceprint
from app.repositories.person import (
    FaceprintRepository,
)
from app.repositories.track import (
    FaceIdentityMatchRepository,
    SpeakerTurnRepository,
)
from app.repositories.unit_of_work import UnitOfWork
from app.services.face_scoring import (
    ASD_CORROBORATION_FLOOR,
    asd_vote_counts,
    centroid,
    corroboration_boosts,
    cosine,
    decide,
    fit_floor_margin,
    mic_lift,
    precision_recall_at_gate,
    rank_persons,
)
from app.services.match_dtos import (
    AutoAssignFit,
    AutoAssignResultRow,
    AutoAssignRun,
    FaceClusterOverview,
)
from app.services.match_face import MatchFace, _samples_by_camera
from app.services.match_reads import MatchReads
from app.services.match_reads import (
    missing_evidence as missing_evidence,
)
from app.services.match_seats import MatchSeats
from app.services.match_write import MatchWrite, _face_assignment_snapshot
from app.services.thresholds import (
    record_auto_assign_calibration,
    resolve_auto_assign_thresholds,
)

logger = logging.getLogger("dossier.matches")


class MatchAuto:
    """Stage collaborator of MatchService."""

    def __init__(
        self,
        uow: UnitOfWork,
        *,
        reads: MatchReads,
        write: MatchWrite,
        seats: MatchSeats,
        face: MatchFace,
    ) -> None:
        self._uow = uow
        self._reads = reads
        self._write = write
        self._seats = seats
        self._face = face

    async def fit_auto_assign_thresholds(self, episode_id: UUID) -> AutoAssignFit:
        """Fit floor+margin on labelled clusters and store them on the model.

        Genuine examples are out-of-sample scores only: a confirmed
        cluster against its person's faceprints excluding any print synced
        from that cluster's representative track (cosine >= 0.999 to the
        representative embedding), plus centroid cosines between distinct
        confirmed clusters of the same person. Impostor examples are every
        confirmed cluster scored against every other enrolled person. The
        bar itself is the midpoint rule in
        :func:`app.services.face_scoring.fit_floor_margin`. Fitted values
        are recorded under ``face_floor``/``face_margin`` in the face
        model's ``metrics["thresholds"]`` (see
        :func:`app.services.thresholds.record_auto_assign_calibration`);
        the ``match_floor`` keys the clustering bars read are untouched.
        """

        episode = await self._reads.require_episode(episode_id)
        grouping = await self._reads._face_grouping(episode)
        persons = await self._face._enrolled_centroids(episode.show_id)
        overviews = [
            self._reads._cluster_overview(grouping, group) for _k, group in grouping.groups
        ]
        group_by_key = dict(grouping.groups)

        def _operator_confirmed(ov: FaceClusterOverview) -> bool:
            # Auto-assigned clusters are not labels: counting them would
            # let the fit reinforce its own previous decisions.
            if not ov.confirmed or ov.person_id is None:
                return False
            info = grouping.auto_info.get(ov.key)
            return not (
                info is not None and info.method == "auto" and info.person_id == ov.person_id
            )

        confirmed = [ov for ov in overviews if _operator_confirmed(ov)]
        auto_excluded_n = sum(
            1
            for ov in overviews
            if ov.confirmed and ov.person_id is not None and not _operator_confirmed(ov)
        )
        genuine_raw_n = 0
        # Distinct genuine relationships, keyed by unordered cluster-pair
        # identity. The print (leave-one-out) path and the cross-centroid
        # path score the SAME relationship for a pair of clusters, so they
        # are deduplicated here: raw candidate count is reported alongside
        # the distinct count, and the cross-centroid score represents the
        # pair when both paths fire.
        genuine_by_pair: dict[tuple[str, ...], float] = {}
        margin_by_pair: dict[tuple[str, ...], float] = {}

        def record_pair(
            pair_key: tuple[str, ...], score: float, margin: float, *, prefer: bool
        ) -> None:
            nonlocal genuine_raw_n
            genuine_raw_n += 1
            if prefer or pair_key not in genuine_by_pair:
                genuine_by_pair[pair_key] = score
                margin_by_pair[pair_key] = margin

        impostors: list[float] = []
        impostor_max_by_key: dict[str, float] = {}
        centroid_by_key: dict[str, tuple[float, ...]] = {}
        prints = self._uow.repo(FaceprintRepository)
        person_clusters: dict[UUID, list[str]] = defaultdict(list)
        for overview in confirmed:
            assert overview.person_id is not None
            person_clusters[overview.person_id].append(overview.key)
        for overview in confirmed:
            assert overview.person_id is not None
            group = group_by_key[overview.key]
            if any(track.embedding is None for track in group):
                continue
            centre = centroid([track.embedding for track in group])
            if centre is None:
                continue
            centroid_by_key[overview.key] = centre
            worst_impostor = -1.0
            for person_id, (_name, person_centre) in persons.items():
                if person_id == overview.person_id or person_centre is None:
                    continue
                score = cosine(centre, person_centre)
                if score is None:
                    continue
                impostors.append(score)
                worst_impostor = max(worst_impostor, score)
            impostor_max_by_key[overview.key] = worst_impostor
            representative = self._reads._representative(group)
            rep_embedding = representative.embedding
            remaining = []
            for row in await prints.list_for_person(overview.person_id):
                sim = cosine(row.embedding, rep_embedding)
                if sim is not None and sim >= 0.999:
                    continue
                remaining.append(row)
            if remaining:
                # Score each remaining print against its own source cluster
                # (the confirmed cluster whose representative it derives
                # from), so every genuine key stays a two-cluster pair.
                # Prints from no cluster here (other episodes) form one
                # external bucket keyed by their ids.
                by_source: dict[str, list[Faceprint]] = {}
                for row in remaining:
                    source_key: str | None = None
                    for other_key in person_clusters[overview.person_id]:
                        other_rep = self._reads._representative(group_by_key[other_key]).embedding
                        other_sim = cosine(row.embedding, other_rep)
                        if other_sim is not None and other_sim >= 0.999:
                            source_key = other_key
                            break
                    by_source.setdefault(source_key or "external", []).append(row)
                for source_key, source_rows in sorted(by_source.items()):
                    own_centre = centroid([list(r.embedding) for r in source_rows])
                    own = cosine(centre, own_centre)
                    if own is None:
                        continue
                    pair_key: tuple[str, ...]
                    if source_key == "external":
                        pair_key = (
                            overview.key,
                            "prints:" + ",".join(sorted(str(r.id) for r in source_rows)),
                        )
                    else:
                        pair_key = tuple(sorted((overview.key, source_key)))
                    record_pair(pair_key, own, own - worst_impostor, prefer=False)
        for keys in person_clusters.values():
            for index, left in enumerate(keys):
                for right in keys[index + 1 :]:
                    if left not in centroid_by_key or right not in centroid_by_key:
                        continue
                    pair = cosine(centroid_by_key[left], centroid_by_key[right])
                    if pair is None:
                        continue
                    pair_margin = pair - max(
                        impostor_max_by_key.get(left, -1.0),
                        impostor_max_by_key.get(right, -1.0),
                    )
                    record_pair(tuple(sorted((left, right))), pair, pair_margin, prefer=True)
        genuine_keys = sorted(genuine_by_pair)
        genuine = [genuine_by_pair[key] for key in genuine_keys]
        genuine_margins = [margin_by_pair[key] for key in genuine_keys]
        try:
            floor, margin = fit_floor_margin(genuine, impostors, genuine_margins)
        except ValueError as exc:
            raise InvalidOperationError(str(exc)) from exc
        precision, recall, separable = precision_recall_at_gate(
            genuine, genuine_margins, impostors, floor, margin
        )
        # An overlapping fit must never enable auto-assign: inseparable
        # fits store enabled=False explicitly. Separable fits preserve
        # any existing kill-switch flag (None = preserve, see recorder).
        enabled_arg: bool | None = None if separable else False
        calibration: dict[str, Any] = {
            "method": "midpoint fit on distinct genuine cluster pairs vs impostor centroid cosines",
            "episode_id": str(episode_id),
            "genuine_n": genuine_raw_n,
            "genuine_distinct_n": len(genuine),
            "impostor_n": len(impostors),
            "genuine_min": round(min(genuine), 4) if genuine else None,
            "impostor_max": round(max(impostors), 4) if impostors else None,
            "genuine_margin_min": round(min(genuine_margins), 4) if genuine_margins else None,
            "fit_precision": round(precision, 4),
            "fit_recall": round(recall, 4),
            "separable": separable,
            "preliminary": True,
            "operator_labelled_only": True,
            "auto_clusters_excluded_n": auto_excluded_n,
            "caveat": "preliminary same-episode fit; precision unmeasured "
            "until an independent golden check",
        }
        async with self._uow.transaction():
            model = await record_auto_assign_calibration(
                self._uow,
                floor=floor,
                margin=margin,
                enabled=enabled_arg,
                calibration=calibration,
            )
        stored = model.metrics.get("thresholds")
        stored_enabled = stored.get("auto_assign_enabled") if isinstance(stored, dict) else None
        return AutoAssignFit(
            floor=floor,
            margin=margin,
            model_id=model.id,
            genuine_n=genuine_raw_n,
            genuine_distinct_n=len(genuine),
            impostor_n=len(impostors),
            genuine_min=min(genuine) if genuine else None,
            impostor_max=max(impostors) if impostors else None,
            genuine_margin_min=min(genuine_margins) if genuine_margins else None,
            fit_precision=precision,
            fit_recall=recall,
            separable=separable,
            enabled=stored_enabled if isinstance(stored_enabled, bool) else False,
        )

    async def auto_assign_faces(self, episode_id: UUID) -> AutoAssignRun:
        """Score every unassigned cluster and assign at the fitted bar.

        The embedding centroid score and margin gate the decision (see
        :mod:`app.services.face_scoring`); mic lift and ASD votes only
        lower the effective floor within the boost cap. Passing clusters
        get confirmed ``face_identity_match`` rows and a ``face_confirm``
        audit event carrying the full provenance payload (score, margin,
        runner-up, boosts, corroboration). No faceprint is synced from an
        auto-assignment: enrolment stays an operator act, so a wrong auto
        match cannot pollute a centroid. With the per-model kill switch
        off, nothing is written and every passing cluster reports
        ``suggest_only``. Revocation is the ordinary manual withdraw in
        the same review UI.
        """

        assignments = self._uow.repo(FaceIdentityMatchRepository)
        async with (
            self._write.conflict_on_retryable(
                "face clusters were updated concurrently; retry the operation"
            ),
            self._uow.transaction(),
        ):
            episode = await self._write._lock_episode(episode_id)
            grouping = await self._reads._face_grouping(episode)
            gate = await resolve_auto_assign_thresholds(self._uow, None)
            persons = await self._face._enrolled_centroids(episode.show_id)
            turns = await self._uow.repo(SpeakerTurnRepository).list_for_episode(episode_id)
            mic_by_person = await self._face._mic_cluster_by_person(episode_id)
            turn_tuples = [
                (
                    turn.cluster,
                    turn.face_track_id,
                    float(cast(Any, turn.asd_score)) if turn.asd_score is not None else None,
                )
                for turn in turns
            ]
            intervals_by_mic: dict[str, list[tuple[float, float]]] = defaultdict(list)
            for turn in turns:
                intervals_by_mic[turn.cluster].append(
                    (float(cast(Any, turn.start_s)), float(cast(Any, turn.end_s)))
                )
            all_tracks = [track for _key, group in grouping.groups for track in group]
            baseline = _samples_by_camera(all_tracks)
            results: list[AutoAssignResultRow] = []
            for key, group in grouping.groups:
                overview = self._reads._cluster_overview(grouping, group)
                if overview.mixed:
                    results.append(
                        AutoAssignResultRow(
                            cluster_key=key,
                            route="skipped_mixed",
                            reason="cluster tracks point at different people",
                        )
                    )
                    continue
                if overview.person_id is not None:
                    results.append(
                        AutoAssignResultRow(
                            cluster_key=key,
                            route="skipped_assigned",
                            person_id=overview.person_id,
                            person_name=overview.person_name,
                            reason="cluster already assigned",
                        )
                    )
                    continue
                if not persons:
                    results.append(
                        AutoAssignResultRow(
                            cluster_key=key,
                            route="unscored",
                            reason="no enrolled faceprints for this show",
                        )
                    )
                    continue
                if any(track.embedding is None for track in group):
                    results.append(
                        AutoAssignResultRow(
                            cluster_key=key,
                            route="unscored",
                            reason="cluster embedding not ready; run embed_faces",
                        )
                    )
                    continue
                centre = centroid([track.embedding for track in group])
                ranked = rank_persons(centre, persons)
                if centre is None or not ranked:
                    results.append(
                        AutoAssignResultRow(
                            cluster_key=key,
                            route="unscored",
                            reason="cluster embedding not ready; run embed_faces",
                        )
                    )
                    continue
                best = ranked[0]
                runner = ranked[1] if len(ranked) > 1 else None
                margin = 1.0 if runner is None else best.score - runner.score
                mic_cluster = mic_by_person.get(best.person_id)
                lift: float | None = None
                if mic_cluster is not None:
                    lift = mic_lift(
                        _samples_by_camera(group),
                        baseline,
                        intervals_by_mic.get(mic_cluster, []),
                    )
                votes, _linked, asd_available = asd_vote_counts(
                    turn_tuples, {track.id for track in group}, mic_cluster
                )
                mic_boost, asd_boost, total_boost = corroboration_boosts(lift, votes)
                effective_floor = gate.floor - total_boost
                base = AutoAssignResultRow(
                    cluster_key=key,
                    route="queued",
                    person_id=best.person_id,
                    person_name=best.person_name,
                    score=round(best.score, 4),
                    margin=round(margin, 4),
                    runner_up_person_id=runner.person_id if runner else None,
                    runner_up_person_name=runner.person_name if runner else None,
                    runner_up_score=round(runner.score, 4) if runner else None,
                    mic_lift=round(lift, 4) if lift is not None else None,
                    asd_votes=votes,
                    asd_available=asd_available,
                    effective_floor=round(effective_floor, 4),
                )
                if not decide(best.score, margin, gate.floor, gate.margin, total_boost):
                    if best.score < effective_floor:
                        reason = (
                            f"score {best.score:.3f} below effective floor "
                            f"{effective_floor:.3f} (fitted floor {gate.floor:.3f})"
                        )
                    else:
                        reason = f"margin {margin:.3f} below bar {gate.margin:.3f}"
                    results.append(replace(base, reason=reason))
                    continue
                if not gate.enabled:
                    results.append(
                        replace(
                            base,
                            route="suggest_only",
                            reason="auto-assign disabled on the face model; suggestion only",
                        )
                    )
                    continue
                before = {
                    str(track.id): _face_assignment_snapshot(grouping.assignments.get(track.id))
                    for track in group
                }
                for track in group:
                    row = grouping.assignments.get(track.id)
                    if row is None:
                        row = await assignments.add(
                            FaceIdentityMatch(episode_id=episode_id, face_track_id=track.id)
                        )
                        grouping.assignments[track.id] = row
                    row.person_id = best.person_id
                    row.confirmed = True
                await self._uow.session.flush()
                await self._write._record_event(
                    episode_id=episode_id,
                    cluster=key,
                    action="face_confirm",
                    person_id=best.person_id,
                    face_track_id=self._reads._representative(group).id,
                    payload={
                        "before": before,
                        "after": {
                            "person_id": str(best.person_id),
                            "confirmed": True,
                        },
                        "provenance": "auto",
                        "score": round(best.score, 4),
                        "margin": round(margin, 4),
                        "runner_up_person_id": str(runner.person_id) if runner else None,
                        "runner_up_person_name": runner.person_name if runner else None,
                        "runner_up_score": round(runner.score, 4) if runner else None,
                        "face_floor": gate.floor,
                        "face_margin": gate.margin,
                        "effective_floor": round(effective_floor, 4),
                        "mic_lift": round(lift, 4) if lift is not None else None,
                        "mic_boost": round(mic_boost, 4),
                        "asd_votes": votes,
                        "asd_available": asd_available,
                        "asd_boost": round(asd_boost, 4),
                        "asd_floor": ASD_CORROBORATION_FLOOR,
                        "threshold_source": gate.source,
                    },
                )
                results.append(
                    replace(
                        base,
                        route="auto_assigned",
                        reason="score and margin clear the fitted bar",
                    )
                )
            refreshed = await self._reads._face_grouping(episode)
            await self._seats._apply_derived_seats(episode, refreshed)
            result = AutoAssignRun(
                enabled=gate.enabled,
                floor=gate.floor,
                margin=gate.margin,
                threshold_source=gate.source,
                results=tuple(results),
            )

        if any(row.route == "auto_assigned" for row in result.results):
            await self._write._refresh_speaker_resolution(episode_id)
        return result
