from datetime import date, datetime

from sqlalchemy import (
    BigInteger,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import TimestampedModel


class Physician(TimestampedModel):
    __tablename__ = "physicians"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    specialisation: Mapped[str | None] = mapped_column(String(200))

    @property
    def display_name(self) -> str:
        return self.name.replace("(fictional)", "").strip()


class Member(TimestampedModel):
    """Pseudonymous member record. Direct identifiers live in MemberIdentity."""

    __tablename__ = "members"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    physician_id: Mapped[str] = mapped_column(ForeignKey("physicians.id"))
    band_id: Mapped[str] = mapped_column(String(32))
    gender: Mapped[str | None] = mapped_column(String(32))
    age_years: Mapped[int | None] = mapped_column(Integer)
    height_cm: Mapped[float | None] = mapped_column(Float)
    timezone: Mapped[str] = mapped_column(String(64), server_default="Asia/Kolkata")
    program_start: Mapped[date] = mapped_column(Date)

    physician: Mapped[Physician] = relationship(lazy="joined")
    identity: Mapped["MemberIdentity"] = relationship(back_populates="member", lazy="joined")


class MemberIdentity(TimestampedModel):
    """Direct identifiers. Never read by the chat context builder."""

    __tablename__ = "member_identity"

    member_id: Mapped[str] = mapped_column(ForeignKey("members.id"), primary_key=True)
    first_name: Mapped[str] = mapped_column(String(100))
    last_name: Mapped[str] = mapped_column(String(100))
    city: Mapped[str | None] = mapped_column(String(100))

    member: Mapped[Member] = relationship(back_populates="identity")


class Consent(TimestampedModel):
    __tablename__ = "consents"
    __table_args__ = (UniqueConstraint("member_id", "consent_type", "recorded_at"),)

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    member_id: Mapped[str] = mapped_column(ForeignKey("members.id"), index=True)
    consent_type: Mapped[str] = mapped_column(String(64))
    granted: Mapped[bool]
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    source: Mapped[str] = mapped_column(String(64))
