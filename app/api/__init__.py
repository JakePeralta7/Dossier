"""HTTP API: routers, Pydantic schemas and dependency wiring."""

from fastapi import APIRouter

from app.api.auth import router as auth_router
from app.api.catalog import router as catalog_router
from app.api.edits import router as edits_router
from app.api.episodes import router as episodes_router
from app.api.exports import router as exports_router
from app.api.health import router as health_router
from app.api.jobs import router as jobs_router
from app.api.matches import router as matches_router
from app.api.people import router as people_router
from app.api.public_v1 import build_public_v1_router
from app.api.resources import router as resources_router
from app.api.seasons import router as seasons_router
from app.api.settings import router as settings_router
from app.api.setup import router as setup_router
from app.api.shows import router as shows_router
from app.api.stats import router as stats_router
from app.api.tokens import router as tokens_router
from app.api.tracks import router as tracks_router
from app.api.training import router as training_router
from app.api.websocket import router as websocket_router

api_router = APIRouter()
api_router.include_router(health_router)
api_router.include_router(setup_router)
api_router.include_router(settings_router)
api_router.include_router(catalog_router)
api_router.include_router(auth_router)
api_router.include_router(tokens_router)
api_router.include_router(shows_router)
api_router.include_router(stats_router)
api_router.include_router(episodes_router)
api_router.include_router(edits_router)
api_router.include_router(resources_router)
api_router.include_router(seasons_router)
api_router.include_router(people_router)
api_router.include_router(matches_router)
api_router.include_router(exports_router)
api_router.include_router(jobs_router)
api_router.include_router(tracks_router)
api_router.include_router(training_router)
api_router.include_router(websocket_router)
# Additive public programmatic surface: /api/v1 clones of the allowlisted JSON
# business operations. Existing /api routes are untouched; the allowlist lives
# in app/api/public_v1.py and never draws from settings/setup/auth/tokens.
api_router.include_router(
    build_public_v1_router(
        shows_router,
        stats_router,
        episodes_router,
        resources_router,
        seasons_router,
        people_router,
        matches_router,
        exports_router,
        jobs_router,
        tracks_router,
        training_router,
    )
)

__all__ = [
    "api_router",
    "auth_router",
    "build_public_v1_router",
    "catalog_router",
    "edits_router",
    "episodes_router",
    "exports_router",
    "health_router",
    "jobs_router",
    "matches_router",
    "people_router",
    "resources_router",
    "seasons_router",
    "settings_router",
    "setup_router",
    "shows_router",
    "stats_router",
    "tokens_router",
    "tracks_router",
    "training_router",
    "websocket_router",
]
