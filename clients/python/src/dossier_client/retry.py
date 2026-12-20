"""Retry policy: classification, exponential backoff with full jitter and budgets.

The executor is the only owner of retries. This module supplies the policy it
applies: which methods and outcomes may be repeated, how long to wait and when
the attempt or elapsed budget is exhausted.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from dataclasses import dataclass

from .errors import RETRYABLE_STATUSES, ConfigurationError

__all__ = [
    "RETRYABLE_STATUSES",
    "SAFE_METHODS",
    "RetryDecision",
    "RetryPolicy",
]

#: Methods that are safe to repeat without any extra contract.
SAFE_METHODS: frozenset[str] = frozenset({"GET", "HEAD", "OPTIONS", "TRACE"})

#: Methods that may be repeated only when the operation declares ``retry_safe``.
RETRY_SAFE_METHODS: frozenset[str] = frozenset({"PUT", "DELETE"})


@dataclass(frozen=True, slots=True)
class RetryDecision:
    """The outcome of one retry classification."""

    retry: bool
    delay: float | None = None
    reason: str = ""


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Bounded retries with exponential backoff and full jitter.

    ``max_attempts`` counts the first attempt, so the default of 3 allows at
    most two retries. ``max_elapsed`` is the total wall-clock budget for one
    logical call. ``retry_after_cap`` bounds a server ``Retry-After`` hint.
    """

    max_attempts: int = 3
    max_elapsed: float = 30.0
    base: float = 0.5
    cap: float = 8.0
    retry_after_cap: float = 60.0

    def __post_init__(self) -> None:
        if (
            isinstance(self.max_attempts, bool)
            or not isinstance(self.max_attempts, int)
            or self.max_attempts < 1
        ):
            raise ConfigurationError(
                f"retry.max_attempts must be an integer >= 1, got {self.max_attempts!r}"
            )
        for name in ("max_elapsed", "base", "cap"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ConfigurationError(f"retry.{name} must be a finite positive number")
        if (
            isinstance(self.retry_after_cap, bool)
            or not isinstance(self.retry_after_cap, (int, float))
            or not math.isfinite(self.retry_after_cap)
            or self.retry_after_cap < 0
        ):
            raise ConfigurationError("retry.retry_after_cap must be a finite number >= 0")

    def method_retryable(self, method: str, *, retry_safe: bool = False) -> bool:
        """Whether ``method`` may be repeated automatically.

        Safe methods always may. ``PUT``/``DELETE`` may only when the operation
        declares ``retry_safe``. ``POST`` (create or action) and ``PATCH`` never
        may: the write might have applied before the connection failed.
        """
        normalized = method.upper()
        if normalized in SAFE_METHODS:
            return True
        if normalized in RETRY_SAFE_METHODS:
            return retry_safe
        return False

    def condition_retryable(
        self,
        *,
        status: int | None = None,
        transport_error: bool = False,
    ) -> bool:
        """Whether the outcome itself is transient.

        Transport errors and 429/502/503/504 are; every other status (all
        other 4xx included) is deterministic.
        """
        if transport_error:
            return True
        return status in RETRYABLE_STATUSES

    def backoff(self, attempt: int, *, rand: Callable[[], float] = random.random) -> float:
        """Full-jitter backoff for the retry that follows ``attempt`` (1-based)."""
        if attempt < 1:
            raise ValueError("attempt must be >= 1")
        ceiling = min(self.cap, self.base * 2 ** (attempt - 1))
        return rand() * ceiling

    def retry_after_delay(self, retry_after: float | None) -> float | None:
        """Clamp a server ``Retry-After`` hint to ``retry_after_cap``."""
        if retry_after is None:
            return None
        return min(max(retry_after, 0.0), self.retry_after_cap)

    def decide(
        self,
        *,
        method: str,
        retry_safe: bool = False,
        attempts: int,
        elapsed: float,
        status: int | None = None,
        transport_error: bool = False,
        retry_after: float | None = None,
        rand: Callable[[], float] = random.random,
    ) -> RetryDecision:
        """Decide whether to retry after ``attempts`` attempts took ``elapsed`` seconds.

        ``attempts`` is the number of attempts already made (1 after the first
        one). The returned delay is zero or more seconds to wait before the
        next attempt, or ``None`` when no retry is allowed.
        """
        if attempts < 1:
            raise ValueError("attempts must be >= 1")
        if elapsed < 0:
            raise ValueError("elapsed must be >= 0")
        if attempts >= self.max_attempts:
            return RetryDecision(False, reason="max attempts reached")
        if elapsed >= self.max_elapsed:
            return RetryDecision(False, reason="retry budget exhausted")
        if not self.method_retryable(method, retry_safe=retry_safe):
            return RetryDecision(False, reason=f"{method.upper()} is not retryable")
        if not self.condition_retryable(status=status, transport_error=transport_error):
            return RetryDecision(False, reason=f"HTTP {status} is not retryable")

        if transport_error:
            reason = "transport error"
        elif status == 429:
            reason = "rate limited"
        else:
            reason = f"HTTP {status}"

        clamped = self.retry_after_delay(retry_after) if status == 429 else None
        delay = clamped if clamped is not None else self.backoff(attempts, rand=rand)
        if elapsed + delay > self.max_elapsed:
            return RetryDecision(False, reason="retry would exceed the total budget")
        return RetryDecision(True, delay=delay, reason=reason)
