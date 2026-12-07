"""Model: a registered ONNX model and its measured metrics."""

from __future__ import annotations

from typing import Any

from sqlalchemy import Boolean, CheckConstraint, Integer, Text, UniqueConstraint, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, CreatedAtMixin, UUIDPrimaryKeyMixin
from app.models.registry import register_model


@register_model("model")
class Model(UUIDPrimaryKeyMixin, CreatedAtMixin, Base):
    __tablename__ = "model"
    __table_args__ = (
        CheckConstraint("kind IN ('voice','face','asd')", name="ck_model_kind"),
        UniqueConstraint("kind", "name", "version"),
    )

    kind: Mapped[str] = mapped_column(Text, nullable=False)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    version: Mapped[str] = mapped_column(Text, nullable=False)
    path: Mapped[str] = mapped_column(Text, nullable=False)
    dim: Mapped[int | None] = mapped_column(Integer, nullable=True)
    normalized: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("true")
    )
    metrics: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
