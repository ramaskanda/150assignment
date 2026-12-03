from datetime import date, datetime
from enum import StrEnum

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import TimestampedModel, check_in


class MetricCategory(StrEnum):
    activity = "activity"
    overnight = "overnight"
    sleep = "sleep"


class DateMeaning(StrEnum):
    calendar_day = "calendar_day"
    night_ending = "night_ending"


class MetricDefinition(TimestampedModel):
    __tablename__ = "metric_definitions"
    __table_args__ = (
        CheckConstraint(check_in("category", MetricCategory), name="category"),
        CheckConstraint(check_in("date_meaning", DateMeaning), name="date_meaning"),
    )

    code: Mapped[str] = mapped_column(String(64), primary_key=True)
    display_name: Mapped[str] = mapped_column(String(100))
    category: Mapped[str] = mapped_column(String(16))
    unit: Mapped[str] = mapped_column(String(32))
    date_meaning: Mapped[str] = mapped_column(String(16))


class BandMetricRaw(TimestampedModel):
    """Every version of every Band reading, as received. Never updated.

    The value in force for (member, metric, date) is the row with the latest
    ``ingested_at`` that arrived before the as-of cutoff; see crud.band.
    """

    __tablename__ = "band_metric_raw"
    __table_args__ = (
        # Exact re-sends (same ingested_at) are dropped on load.
        UniqueConstraint("member_id", "metric_code", "metric_date", "ingested_at"),
        Index(
            "ix_band_metric_raw_lookup",
            "member_id",
            "metric_date",
            "metric_code",
            "ingested_at",
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    member_id: Mapped[str] = mapped_column(ForeignKey("members.id"))
    band_id: Mapped[str] = mapped_column(String(32))
    metric_code: Mapped[str] = mapped_column(ForeignKey("metric_definitions.code"))
    metric_date: Mapped[date] = mapped_column(Date)
    value: Mapped[float] = mapped_column(Float)
    unit: Mapped[str] = mapped_column(String(32))
    sample_count: Mapped[int | None] = mapped_column(Integer)
    ingested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
