"""HTTP API: routers, Pydantic schemas and dependency wiring."""

from fastapi import APIRouter

from app.api.episodes import router as episodes_router
from app.api.health import router as health_router
from app.api.people import router as people_router
from app.api.shows import router as shows_router

api_router = APIRouter()
api_router.include_router(health_router)
api_router.include_router(shows_router)
api_router.include_router(episodes_router)
api_router.include_router(people_router)

__all__ = ["api_router", "episodes_router", "health_router", "people_router", "shows_router"]
