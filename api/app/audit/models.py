from typing import Any

from sqlalchemy import BigInteger, ForeignKey, Index, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import TimestampedModel


class AuditLog(TimestampedModel):
    """Who read or did what. Records what was accessed, never health values."""

    __tablename__ = "audit_log"
    __table_args__ = (Index("ix_audit_log_member_created", "member_id", "created_at"),)

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    actor: Mapped[str] = mapped_column(String(64))
    member_id: Mapped[str | None] = mapped_column(ForeignKey("members.id"))
    action: Mapped[str] = mapped_column(String(64))
    detail: Mapped[dict[str, Any] | None]
    note: Mapped[str | None] = mapped_column(Text)
