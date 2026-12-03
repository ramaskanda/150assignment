import uuid
from datetime import date, datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import (
    CheckConstraint,
    Date,
    DateTime,
    ForeignKey,
    Index,
    String,
    Text,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import TimestampedModel, check_in


class EscalationSource(StrEnum):
    today_rule = "today_rule"
    chat_code_check = "chat_code_check"
    chat_ai_flag = "chat_ai_flag"
    chat_post_check = "chat_post_check"


class EscalationCategory(StrEnum):
    emergency = "emergency"
    medication = "medication"
    band_reading = "band_reading"
    pregnancy = "pregnancy"
    diagnosis = "diagnosis"
    symptom = "symptom"


class Urgency(StrEnum):
    urgent = "urgent"
    routine = "routine"


class EscalationStatus(StrEnum):
    sent = "sent"
    acknowledged = "acknowledged"
    closed = "closed"


class Escalation(TimestampedModel):
    """A red flag sent to the member's physician (simulated delivery)."""

    __tablename__ = "escalations"
    __table_args__ = (
        CheckConstraint(check_in("source", EscalationSource), name="source"),
        CheckConstraint(check_in("category", EscalationCategory), name="category"),
        CheckConstraint(check_in("urgency", Urgency), name="urgency"),
        CheckConstraint(check_in("status", EscalationStatus), name="status"),
        Index("ix_escalations_member_created", "member_id", "created_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    member_id: Mapped[str] = mapped_column(ForeignKey("members.id"))
    physician_id: Mapped[str] = mapped_column(ForeignKey("physicians.id"))
    source: Mapped[str] = mapped_column(String(32))
    query_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("chat_queries.id"))
    category: Mapped[str] = mapped_column(String(32))
    urgency: Mapped[str] = mapped_column(String(16))
    as_of_date: Mapped[date] = mapped_column(Date)
    reason: Mapped[str] = mapped_column(Text)
    evidence: Mapped[list[Any] | None]
    status: Mapped[str] = mapped_column(String(16), server_default=EscalationStatus.sent.value)
    acknowledged_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    closed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
