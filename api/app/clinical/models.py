from datetime import date, datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    String,
    Text,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import TimestampedModel, check_in


class BiomarkerStatus(StrEnum):
    optimal = "optimal"
    outside_optimal = "outside_optimal"
    above_reference = "above_reference"
    below_reference = "below_reference"


class ProtocolStatus(StrEnum):
    signed = "signed"
    superseded = "superseded"


class LabDocument(TimestampedModel):
    __tablename__ = "lab_documents"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    member_id: Mapped[str] = mapped_column(ForeignKey("members.id"), index=True)
    doc_type: Mapped[str | None] = mapped_column(String(64))
    filename: Mapped[str | None] = mapped_column(String(255))
    uploaded_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class BiomarkerResult(TimestampedModel):
    __tablename__ = "biomarker_results"
    __table_args__ = (
        CheckConstraint(check_in("status", BiomarkerStatus), name="status"),
        Index("ix_biomarker_results_lookup", "member_id", "biomarker_name", "measured_at"),
    )

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    member_id: Mapped[str] = mapped_column(ForeignKey("members.id"))
    document_id: Mapped[str | None] = mapped_column(ForeignKey("lab_documents.id"))
    biomarker_name: Mapped[str] = mapped_column(String(200))
    category: Mapped[str | None] = mapped_column(String(64))
    value: Mapped[float | None] = mapped_column(Float)
    value_text: Mapped[str | None] = mapped_column(String(64))
    unit: Mapped[str] = mapped_column(String(32))
    unit_raw: Mapped[str] = mapped_column(String(32))
    measured_at: Mapped[date] = mapped_column(Date)
    ref_low: Mapped[float | None] = mapped_column(Float)
    ref_high: Mapped[float | None] = mapped_column(Float)
    opt_low: Mapped[float | None] = mapped_column(Float)
    opt_high: Mapped[float | None] = mapped_column(Float)
    status: Mapped[str] = mapped_column(String(32))
    interpretation: Mapped[str] = mapped_column(Text)


class YouAgeScore(TimestampedModel):
    __tablename__ = "youage_scores"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    member_id: Mapped[str] = mapped_column(ForeignKey("members.id"), index=True)
    calculated_at: Mapped[date | None] = mapped_column(Date)
    chronological_age: Mapped[float | None] = mapped_column(Float)
    youage: Mapped[float | None] = mapped_column(Float)
    status: Mapped[str] = mapped_column(String(32))
    pending_reason: Mapped[str | None] = mapped_column(Text)
    organs: Mapped[list[Any]] = mapped_column(server_default=text("'[]'::jsonb"))


class Protocol(TimestampedModel):
    """Physician-signed plan. Stored as signed; the app never edits it."""

    __tablename__ = "protocols"
    __table_args__ = (
        CheckConstraint(check_in("status", ProtocolStatus), name="status"),
        Index(
            "uq_protocols_one_signed_per_member",
            "member_id",
            unique=True,
            postgresql_where=text("status = 'signed' AND is_active"),
        ),
    )

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    member_id: Mapped[str] = mapped_column(ForeignKey("members.id"))
    signed_by: Mapped[str] = mapped_column(ForeignKey("physicians.id"))
    status: Mapped[str] = mapped_column(String(16))
    issued_at: Mapped[date] = mapped_column(Date)
    next_review: Mapped[date | None] = mapped_column(Date)
    synopsis: Mapped[str | None] = mapped_column(Text)
    # daily_targets, weekly_training, nutrition, supplements, medications, interception
    body: Mapped[dict[str, Any]]


class IntakeAnswers(TimestampedModel):
    """Case-sheet answers as written. "Not recorded" means unknown, not "no"."""

    __tablename__ = "intake_answers"

    member_id: Mapped[str] = mapped_column(ForeignKey("members.id"), primary_key=True)
    answers: Mapped[dict[str, Any]]
    recorded_at: Mapped[date | None] = mapped_column(Date)
