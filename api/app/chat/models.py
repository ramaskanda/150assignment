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
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import TimestampedModel, check_in


class ResponseAuthor(StrEnum):
    assistant = "assistant"
    system = "system"
    physician = "physician"


class ResponseKind(StrEnum):
    answer = "answer"
    partial = "partial"
    not_in_data = "not_in_data"
    escalation = "escalation"
    refusal = "refusal"
    fallback = "fallback"
    error = "error"
    timeout = "timeout"

    @property
    def delivered(self) -> bool:
        """A reply the member actually received. Errors and timeouts are kept for
        audit but never shown in history or sent to the model as context."""
        return self not in (ResponseKind.error, ResponseKind.timeout)


DELIVERED_KINDS = tuple(k.value for k in ResponseKind if k.delivered)


class HandledBy(StrEnum):
    code_check = "code_check"
    model = "model"
    physician = "physician"
    system = "system"


class ChatSessionStatus(StrEnum):
    open = "open"
    closed = "closed"


class ChatSession(TimestampedModel):
    __tablename__ = "chat_sessions"
    __table_args__ = (
        CheckConstraint(check_in("status", ChatSessionStatus), name="status"),
        Index("ix_chat_sessions_member_activity", "member_id", "last_activity_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    member_id: Mapped[str] = mapped_column(ForeignKey("members.id"))
    title: Mapped[str] = mapped_column(String(120), server_default="New conversation")
    # AI-written summary of turns older than the history window. Never a citation source.
    summary: Mapped[str | None] = mapped_column(Text)
    summary_through_seq: Mapped[int | None] = mapped_column(Integer)
    turn_count: Mapped[int] = mapped_column(Integer, server_default="0", default=0)
    status: Mapped[str] = mapped_column(String(16), server_default=ChatSessionStatus.open.value)
    last_activity_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    queries: Mapped[list["ChatQuery"]] = relationship(
        back_populates="session", order_by="ChatQuery.seq"
    )


class ChatQuery(TimestampedModel):
    """What the member asked. One query has one or more responses (retries,
    error then success, physician follow-up)."""

    __tablename__ = "chat_queries"
    __table_args__ = (
        UniqueConstraint("session_id", "seq"),
        # Idempotency: a network retry from the UI re-sends the same client id.
        UniqueConstraint("member_id", "client_query_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    session_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("chat_sessions.id"), index=True)
    member_id: Mapped[str] = mapped_column(ForeignKey("members.id"))
    client_query_id: Mapped[uuid.UUID] = mapped_column(Uuid)
    seq: Mapped[int] = mapped_column(Integer)
    text: Mapped[str] = mapped_column(Text)
    as_of_date: Mapped[date] = mapped_column(Date)

    session: Mapped[ChatSession] = relationship(back_populates="queries")
    responses: Mapped[list["ChatResponse"]] = relationship(
        back_populates="query", order_by="ChatResponse.created_at"
    )


class ChatResponse(TimestampedModel):
    """Every outcome for a query, including errors and timeouts. Insert-only."""

    __tablename__ = "chat_responses"
    __table_args__ = (
        CheckConstraint(check_in("author", ResponseAuthor), name="author"),
        CheckConstraint(check_in("kind", ResponseKind), name="kind"),
        CheckConstraint(check_in("handled_by", HandledBy), name="handled_by"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    query_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("chat_queries.id"), index=True)
    member_id: Mapped[str] = mapped_column(ForeignKey("members.id"))
    author: Mapped[str] = mapped_column(String(16))
    kind: Mapped[str] = mapped_column(String(16))
    handled_by: Mapped[str] = mapped_column(String(16))
    text: Mapped[str] = mapped_column(Text)
    citations: Mapped[list[Any] | None]
    tool_calls: Mapped[list[Any] | None]
    checks: Mapped[dict[str, Any] | None]
    error_detail: Mapped[str | None] = mapped_column(Text)
    escalation_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("escalations.id"))
    model: Mapped[str | None] = mapped_column(String(64))
    input_tokens: Mapped[int | None] = mapped_column(Integer)
    output_tokens: Mapped[int | None] = mapped_column(Integer)
    cache_read_tokens: Mapped[int | None] = mapped_column(Integer)
    latency_ms: Mapped[int | None] = mapped_column(Integer)

    query: Mapped[ChatQuery] = relationship(back_populates="responses")
    escalation: Mapped["Escalation | None"] = relationship(lazy="joined")  # noqa: F821

    @property
    def delivered(self) -> bool:
        return ResponseKind(self.kind).delivered

    @property
    def escalation_category(self) -> str | None:
        return self.escalation.category if self.escalation else None

    @property
    def escalation_urgency(self) -> str | None:
        return self.escalation.urgency if self.escalation else None
