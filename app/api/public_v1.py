"""Public programmatic API v1: an additive, allowlisted ``/api/v1`` surface.

The existing UI/session routes under ``/api`` are unchanged; v1 re-exposes only
the explicitly allowlisted JSON business operations under ``/api/v1`` with
stable, explicit operation ids. Routes are never copied by hand: each entry
references its source ``(method, path)`` and the clone reuses the original
endpoint, response model, dependencies and error documentation.

Excluded on purpose (never part of the public contract): settings/config,
setup/bootstrap, the auth/OIDC lifecycle, token management, editor capability
sessions, multipart uploads, binary media/download/thumbnail responses, text
exports and the WebSocket feed. :func:`build_public_v1_router` fails closed
when an allowlisted source route disappears or an operation id collides.
"""

from __future__ import annotations

from dataclasses import dataclass

from fastapi import APIRouter
from fastapi.routing import APIRoute

V1_PREFIX = "/api/v1"


@dataclass(frozen=True, slots=True)
class PublicOperation:
    """One allowlisted operation: source identity plus its public id."""

    method: str
    source_path: str
    operation_id: str


#: The explicit public allowlist. Read operations need ``read`` (or
#: ``write``); unsafe methods need ``write``.
PUBLIC_OPERATIONS: tuple[PublicOperation, ...] = (
    # shows
    PublicOperation("GET", "/api/shows", "shows_list"),
    PublicOperation("POST", "/api/shows", "shows_create"),
    PublicOperation("GET", "/api/shows/{show_id}", "shows_get"),
    PublicOperation("GET", "/api/shows/{show_id}/people", "shows_list_people"),
    # stats
    PublicOperation("GET", "/api/episodes/{episode_id}/stats", "stats_episode"),
    PublicOperation(
        "GET",
        "/api/shows/{show_id}/seasons/{season_id}/stats",
        "stats_season",
    ),
    PublicOperation("GET", "/api/shows/{show_id}/stats", "stats_show"),
    # episodes
    PublicOperation("GET", "/api/shows/{show_id}/episodes", "episodes_list"),
    PublicOperation("POST", "/api/shows/{show_id}/episodes", "episodes_create"),
    PublicOperation("GET", "/api/episodes/{episode_id}", "episodes_get"),
    PublicOperation("DELETE", "/api/episodes/{episode_id}", "episodes_delete"),
    PublicOperation("PATCH", "/api/episodes/{episode_id}/season", "episodes_move_to_season"),
    PublicOperation(
        "PATCH",
        "/api/episodes/{episode_id}/sources/{source_id}/kind",
        "episodes_set_source_kind",
    ),
    PublicOperation("POST", "/api/episodes/{episode_id}/ingest", "episodes_ingest"),
    PublicOperation("POST", "/api/episodes/{episode_id}/analyze", "episodes_analyze"),
    # show resources (JSON metadata only; file/thumb and multipart stay out)
    PublicOperation("GET", "/api/shows/{show_id}/resources", "resources_list"),
    PublicOperation(
        "PATCH",
        "/api/shows/{show_id}/resources/{resource_id}",
        "resources_update",
    ),
    PublicOperation(
        "POST",
        "/api/shows/{show_id}/resources/{resource_id}/archive",
        "resources_archive",
    ),
    PublicOperation(
        "POST",
        "/api/shows/{show_id}/resources/{resource_id}/restore",
        "resources_restore",
    ),
    # seasons
    PublicOperation("POST", "/api/shows/{show_id}/seasons", "seasons_create"),
    PublicOperation("GET", "/api/shows/{show_id}/seasons", "seasons_list"),
    PublicOperation("PATCH", "/api/shows/{show_id}/seasons/{season_id}", "seasons_rename"),
    PublicOperation("DELETE", "/api/shows/{show_id}/seasons/{season_id}", "seasons_delete"),
    # people
    PublicOperation("GET", "/api/people", "people_list"),
    PublicOperation("POST", "/api/people", "people_create"),
    PublicOperation("GET", "/api/people/{person_id}", "people_get"),
    PublicOperation("PATCH", "/api/people/{person_id}", "people_update"),
    PublicOperation("DELETE", "/api/people/{person_id}", "people_delete"),
    PublicOperation("GET", "/api/people/{person_id}/voiceprints", "people_list_voiceprints"),
    PublicOperation("PUT", "/api/people/{person_id}/seats/{camera_key}", "people_set_seat"),
    PublicOperation("POST", "/api/people/{person_id}/enroll", "people_enroll"),
    # matching / identity
    PublicOperation("GET", "/api/episodes/{episode_id}/matches", "identity_matches"),
    PublicOperation(
        "GET",
        "/api/episodes/{episode_id}/matches/carryover-preview",
        "identity_carryover_preview",
    ),
    PublicOperation("GET", "/api/episodes/{episode_id}/face-clusters", "identity_face_clusters"),
    PublicOperation(
        "POST",
        "/api/episodes/{episode_id}/face-clusters/merge",
        "identity_merge_face_clusters",
    ),
    PublicOperation(
        "POST",
        "/api/episodes/{episode_id}/face-clusters/split",
        "identity_split_face_cluster",
    ),
    PublicOperation(
        "POST",
        "/api/episodes/{episode_id}/face-clusters/{cluster_key}/assign",
        "identity_assign_face_cluster",
    ),
    PublicOperation(
        "POST",
        "/api/episodes/{episode_id}/face-tracks/{track_id}/exclude",
        "identity_exclude_face_track",
    ),
    PublicOperation("POST", "/api/episodes/{episode_id}/clusters/merge", "identity_merge_clusters"),
    PublicOperation(
        "GET",
        "/api/episodes/{episode_id}/matches/suggestions",
        "identity_suggest_matches",
    ),
    PublicOperation(
        "POST",
        "/api/episodes/{episode_id}/matches/{cluster}/split",
        "identity_split_cluster",
    ),
    PublicOperation("POST", "/api/episodes/{episode_id}/match", "identity_upsert_match"),
    PublicOperation(
        "POST",
        "/api/episodes/{episode_id}/matches/carryover-confirm",
        "identity_carryover_confirm",
    ),
    PublicOperation(
        "GET",
        "/api/episodes/{episode_id}/face-clusters/seed-proposals",
        "identity_seed_proposals",
    ),
    PublicOperation(
        "POST",
        "/api/episodes/{episode_id}/face-clusters/{cluster_key}/enrol",
        "identity_enrol_face_exemplar",
    ),
    PublicOperation(
        "POST",
        "/api/episodes/{episode_id}/face-clusters/auto-assign/fit",
        "identity_fit_auto_assign",
    ),
    PublicOperation(
        "POST",
        "/api/episodes/{episode_id}/face-clusters/auto-assign",
        "identity_auto_assign_faces",
    ),
    PublicOperation("POST", "/api/episodes/{episode_id}/seats/derive", "identity_derive_seats"),
    # exports (job-accepting JSON endpoints only; downloads stay out)
    PublicOperation("POST", "/api/episodes/{episode_id}/export", "exports_episode"),
    PublicOperation(
        "POST",
        "/api/shows/{show_id}/export/roster-bundle",
        "exports_show_roster_bundle",
    ),
    # jobs
    PublicOperation("POST", "/api/jobs", "jobs_enqueue"),
    PublicOperation("GET", "/api/jobs", "jobs_list"),
    PublicOperation("GET", "/api/jobs/{job_id}", "jobs_get"),
    PublicOperation("POST", "/api/jobs/{job_id}/cancel", "jobs_cancel"),
    # tracks / turns / transcript
    PublicOperation("GET", "/api/episodes/{episode_id}/tracks", "tracks_list"),
    PublicOperation("GET", "/api/episodes/{episode_id}/turns", "turns_list"),
    PublicOperation("GET", "/api/episodes/{episode_id}/speaker-audit", "turns_speaker_audit"),
    PublicOperation(
        "POST",
        "/api/episodes/{episode_id}/speaker-resolution",
        "turns_resolve_speakers",
    ),
    PublicOperation(
        "GET",
        "/api/episodes/{episode_id}/unattributed-turns",
        "turns_list_unattributed",
    ),
    PublicOperation(
        "POST",
        "/api/episodes/{episode_id}/turns/{turn_id}/speaker-override",
        "turns_override_speaker",
    ),
    PublicOperation("GET", "/api/episodes/{episode_id}/transcript", "transcript_get"),
    # training runs
    PublicOperation("POST", "/api/training/runs", "training_create_run"),
    PublicOperation("GET", "/api/training/runs", "training_list_runs"),
    PublicOperation("GET", "/api/training/runs/{run_id}", "training_get_run"),
)

#: Operation ids the contract check pins (derived, never hand-edited).
PUBLIC_OPERATION_IDS: frozenset[str] = frozenset(
    operation.operation_id for operation in PUBLIC_OPERATIONS
)


def _add_clone(router: APIRouter, route: APIRoute, *, v1_path: str, operation_id: str) -> None:
    """Add one v1 route reusing every behaviour-bearing source attribute."""

    router.add_api_route(
        v1_path,
        route.endpoint,
        response_model=route.response_model,
        status_code=route.status_code,
        tags=["public-v1"],
        dependencies=list(route.dependencies),
        summary=route.summary,
        description=route.description,
        response_description=route.response_description,
        responses=route.responses,
        deprecated=bool(route.deprecated),
        name=operation_id,
        methods=set(route.methods or ()),
        operation_id=operation_id,
        response_model_include=route.response_model_include,
        response_model_exclude=route.response_model_exclude,
        response_model_by_alias=route.response_model_by_alias,
        response_model_exclude_unset=route.response_model_exclude_unset,
        response_model_exclude_defaults=route.response_model_exclude_defaults,
        response_model_exclude_none=route.response_model_exclude_none,
        include_in_schema=route.include_in_schema,
        response_class=route.response_class,
        openapi_extra=route.openapi_extra,
    )


def build_public_v1_router(*sources: APIRouter) -> APIRouter:
    """Clone the allowlisted source routes under ``/api/v1`` (fail closed)."""

    by_route: dict[tuple[str, str], APIRoute] = {}
    for source in sources:
        for route in source.routes:
            if not isinstance(route, APIRoute):
                continue
            for method in route.methods or ():
                by_route[(method.upper(), route.path)] = route

    router = APIRouter(tags=["public-v1"])
    seen: set[str] = set()
    for operation in PUBLIC_OPERATIONS:
        if operation.operation_id in seen:
            raise RuntimeError(f"duplicate public operation id {operation.operation_id!r}")
        seen.add(operation.operation_id)
        source_route = by_route.get((operation.method, operation.source_path))
        if source_route is None:
            raise RuntimeError(
                "public v1 operation "
                f"{operation.operation_id!r} has no source route "
                f"{operation.method} {operation.source_path}"
            )
        if not operation.source_path.startswith("/api/"):
            raise RuntimeError(f"public v1 source {operation.source_path!r} is not an /api route")
        v1_path = V1_PREFIX + operation.source_path[len("/api") :]
        _add_clone(router, source_route, v1_path=v1_path, operation_id=operation.operation_id)
    return router


__all__ = [
    "PUBLIC_OPERATIONS",
    "PUBLIC_OPERATION_IDS",
    "PublicOperation",
    "V1_PREFIX",
    "build_public_v1_router",
]
