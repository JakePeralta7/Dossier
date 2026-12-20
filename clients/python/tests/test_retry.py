"""Retry classification, backoff and budgets."""

from __future__ import annotations

import pytest

from dossier_client.errors import ConfigurationError
from dossier_client.retry import RetryPolicy


def test_defaults() -> None:
    policy = RetryPolicy()
    assert policy.max_attempts == 3
    assert policy.max_elapsed == 30.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_attempts": 0},
        {"max_attempts": True},
        {"max_elapsed": 0},
        {"base": float("inf")},
        {"cap": -1},
        {"retry_after_cap": -0.5},
    ],
)
def test_invalid_configuration_is_rejected(kwargs: dict[str, object]) -> None:
    with pytest.raises(ConfigurationError):
        RetryPolicy(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("method", "retry_safe", "expected"),
    [
        ("GET", False, True),
        ("HEAD", False, True),
        ("POST", False, False),
        ("PATCH", False, False),
        ("PUT", False, False),
        ("PUT", True, True),
        ("DELETE", False, False),
        ("DELETE", True, True),
    ],
)
def test_method_retryability(method: str, retry_safe: bool, expected: bool) -> None:
    assert RetryPolicy().method_retryable(method, retry_safe=retry_safe) is expected


@pytest.mark.parametrize(
    ("status", "transport_error", "expected"),
    [
        (None, True, True),
        (429, False, True),
        (502, False, True),
        (503, False, True),
        (504, False, True),
        (500, False, False),
        (400, False, False),
        (401, False, False),
        (404, False, False),
        (422, False, False),
        (None, False, False),
    ],
)
def test_condition_retryability(status: int | None, transport_error: bool, expected: bool) -> None:
    assert (
        RetryPolicy().condition_retryable(status=status, transport_error=transport_error)
        is expected
    )


def test_backoff_is_full_jitter_and_capped() -> None:
    policy = RetryPolicy(base=1.0, cap=4.0)
    assert policy.backoff(1, rand=lambda: 0.5) == 0.5
    assert policy.backoff(3, rand=lambda: 0.5) == 2.0
    assert policy.backoff(10, rand=lambda: 1.0) == 4.0
    with pytest.raises(ValueError):
        policy.backoff(0)


def test_retry_after_is_clamped() -> None:
    policy = RetryPolicy(retry_after_cap=10)
    assert policy.retry_after_delay(None) is None
    assert policy.retry_after_delay(3) == 3
    assert policy.retry_after_delay(30) == 10
    assert policy.retry_after_delay(-5) == 0


def test_decide_retries_transient_safe_requests() -> None:
    decision = RetryPolicy().decide(method="GET", attempts=1, elapsed=0.0, status=503)
    assert decision.retry is True
    assert decision.delay is not None


def test_decide_stops_at_max_attempts() -> None:
    decision = RetryPolicy(max_attempts=2).decide(method="GET", attempts=2, elapsed=0.0, status=503)
    assert decision.retry is False
    assert "max attempts" in decision.reason


def test_decide_stops_when_budget_is_exhausted() -> None:
    decision = RetryPolicy(max_elapsed=1).decide(method="GET", attempts=1, elapsed=1.5, status=503)
    assert decision.retry is False
    assert "budget" in decision.reason


def test_decide_never_retries_unsafe_methods_by_default() -> None:
    decision = RetryPolicy().decide(method="POST", attempts=1, elapsed=0.0, status=503)
    assert decision.retry is False
    assert "not retryable" in decision.reason


def test_decide_never_retries_deterministic_statuses() -> None:
    decision = RetryPolicy().decide(method="GET", attempts=1, elapsed=0.0, status=404)
    assert decision.retry is False


def test_decide_uses_retry_after_for_429() -> None:
    decision = RetryPolicy(retry_after_cap=5).decide(
        method="GET", attempts=1, elapsed=0.0, status=429, retry_after=30
    )
    assert decision.retry is True
    assert decision.delay == 5


def test_decide_stops_when_the_retry_would_exceed_the_budget() -> None:
    decision = RetryPolicy(max_elapsed=1, base=5).decide(
        method="GET", attempts=1, elapsed=0.5, status=503, rand=lambda: 1.0
    )
    assert decision.retry is False
    assert "budget" in decision.reason
