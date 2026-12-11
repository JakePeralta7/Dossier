"""Shared API schema base and pagination envelope."""

from __future__ import annotations

from typing import TypeVar

from pydantic import BaseModel, ConfigDict

T = TypeVar("T")


class APIModel(BaseModel):
    # Unknown keys are rejected (422) rather than silently dropped: a stale
    # or misspelled field name (e.g. the removed ``server_path``) must fail
    # loudly instead of degrading into a different request shape.
    model_config = ConfigDict(from_attributes=True, extra="forbid")


class Page[T](APIModel):
    items: list[T]
    total: int
    limit: int
    offset: int
