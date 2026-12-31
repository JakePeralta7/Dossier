"""Shared test helpers for API assertions and common fixtures."""

from __future__ import annotations

from uuid import uuid4

from httpx import AsyncClient, Response

from app.api.schemas.errors import ErrorOut


def assert_error(response: Response, status: int, code: str | None = None) -> ErrorOut:
    """Assert the status and that the body validates against the one schema."""

    assert response.status_code == status, response.text
    error = ErrorOut.model_validate(response.json())
    # Canonical members are authoritative for every handled error.
    assert error.type == "about:blank"
    assert error.title
    assert error.status == status
    assert error.instance is not None
    if code is not None:
        assert error.code == code
    return error


async def season_id(client: AsyncClient, show_id: object) -> str:
    """Create a season via the API and return its id."""

    response = await client.post(
        f"/api/shows/{show_id}/seasons",
        json={"name": f"Season {uuid4().hex[:8]}"},
    )
    assert response.status_code == 201, response.text
    return response.json()["id"]
