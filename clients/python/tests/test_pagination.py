"""Page normalization and capped iteration over mixed Dossier list shapes."""

from __future__ import annotations

import json

import pytest

from dossier_client.errors import ProtocolError
from dossier_client.executor import OperationResult
from dossier_client.pagination import Page, aiter_all, iter_all
from dossier_client.testing import make_response


def result(data: object, status: int = 200) -> OperationResult:
    return OperationResult(
        operation_id="shows_list",
        status=status,
        data=data,  # type: ignore[arg-type]
        headers={},
        request_id=None,
        attempts=1,
    )


def test_from_result_reads_a_page_envelope() -> None:
    page = Page.from_result(result({"items": [1, 2], "total": 5, "limit": 2, "offset": 2}))
    assert page.items == (1, 2)
    assert page.total == 5
    assert page.limit == 2
    assert page.offset == 2
    assert page.has_more is True
    assert page.next_offset == 4


def test_from_result_reads_a_generated_page_model() -> None:
    from dossier_client.models import PageShowOut

    model = PageShowOut.model_validate(
        {
            "items": [
                {
                    "id": "0190f2c0-0000-7000-8000-000000000001",
                    "name": "S",
                    "language": "en",
                    "created_at": "2026-01-01T00:00:00Z",
                    "updated_at": "2026-01-01T00:00:00Z",
                }
            ],
            "total": 1,
            "limit": 50,
            "offset": 0,
        }
    )
    page = Page.from_result(result(model))
    assert len(page.items) == 1
    assert page.has_more is False


def test_from_result_reads_a_bare_array() -> None:
    page = Page.from_result(result(["a", "b"]))
    assert page.items == ("a", "b")
    assert page.total is None
    assert page.has_more is False  # no total and no limit: nothing more to claim


def test_from_result_reads_a_single_object_as_one_item() -> None:
    page = Page.from_result(result({"id": 1}))
    assert page.items == ({"id": 1},)
    assert page.has_more is False


def test_from_result_handles_none() -> None:
    assert Page.from_result(result(None)).items == ()


def test_from_result_decodes_a_raw_response() -> None:
    raw = make_response(200, {"items": [1], "total": 1, "limit": 1, "offset": 0})
    page = Page.from_result(raw)
    assert page.items == (1,)


def test_from_result_rejects_invalid_raw_json() -> None:
    raw = make_response(200, None, headers={"content-type": "application/json"})
    raw = type(raw)(status_code=200, headers={}, content=b"not json", request_id=None)
    with pytest.raises(ProtocolError):
        Page.from_result(raw)


def test_from_result_rejects_an_envelope_without_items() -> None:
    with pytest.raises(ProtocolError):
        Page.from_result(result({"total": 1}))


def test_has_more_uses_the_limit_when_total_is_unknown() -> None:
    page = Page(items=tuple(range(3)), limit=3)
    assert page.has_more is True
    assert Page(items=tuple(range(2)), limit=3).has_more is False
    assert Page(items=(), limit=3).has_more is False


def test_iter_all_walks_until_total_is_reached() -> None:
    pages = {
        0: {"items": [1, 2], "total": 5, "limit": 2, "offset": 0},
        2: {"items": [3, 4], "total": 5, "limit": 2, "offset": 2},
        4: {"items": [5], "total": 5, "limit": 2, "offset": 4},
    }
    calls: list[tuple[int, int]] = []

    def fetch(offset: int, limit: int) -> object:
        calls.append((offset, limit))
        return result(pages[offset])

    assert list(iter_all(fetch, page_size=2)) == [1, 2, 3, 4, 5]
    assert calls == [(0, 2), (2, 2), (4, 2)]


def test_iter_all_stops_on_an_empty_page() -> None:
    pages = iter(
        [
            {"items": [1], "total": 9, "limit": 1, "offset": 0},
            {"items": [], "total": 9, "limit": 1, "offset": 1},
        ]
    )
    assert list(iter_all(lambda offset, limit: result(next(pages)), page_size=1)) == [1]


def test_iter_all_honours_max_rows() -> None:
    calls: list[tuple[int, int]] = []

    def fetch(offset: int, limit: int) -> object:
        calls.append((offset, limit))
        return result(
            {
                "items": list(range(offset, offset + limit)),
                "total": 1000,
                "limit": limit,
                "offset": offset,
            }
        )

    rows = list(iter_all(fetch, page_size=10, max_rows=25))
    assert rows == list(range(25))
    assert sum(limit for _, limit in calls) <= 10 + 10 + 5


def test_iter_all_validates_arguments() -> None:
    with pytest.raises(ValueError):
        list(iter_all(lambda offset, limit: result([]), page_size=0))
    with pytest.raises(ValueError):
        list(iter_all(lambda offset, limit: result([]), max_rows=-1))


async def test_aiter_all_mirrors_iter_all() -> None:
    pages = {
        0: {"items": [1, 2], "total": 3, "limit": 2, "offset": 0},
        2: {"items": [3], "total": 3, "limit": 2, "offset": 2},
    }
    calls: list[tuple[int, int]] = []

    async def fetch(offset: int, limit: int) -> object:
        calls.append((offset, limit))
        return result(pages[offset])

    assert [item async for item in aiter_all(fetch, page_size=2)] == [1, 2, 3]
    assert calls == [(0, 2), (2, 2)]


def test_page_reads_json_from_a_dict_payload() -> None:
    raw = json.dumps({"items": [7], "total": 1, "limit": 1, "offset": 0}).encode()
    response = make_response(200, None)
    response = type(response)(status_code=200, headers={}, content=raw, request_id=None)
    assert Page.from_result(response).items == (7,)
