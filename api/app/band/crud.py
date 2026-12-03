"""Band reads. Every read resolves duplicates and late arrivals the same way:

- only rows that arrived before the as-of cutoff (end of the as-of day in the
  member's timezone) count, so an earlier date shows what was known then;
- for each (metric, date) the row with the latest ``ingested_at`` wins.
"""

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from sqlalchemy import and_, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.audit import crud as audit
from app.band.models import BandMetricRaw
from app.members.models import Member


def as_of_cutoff(as_of: date, timezone: str) -> datetime:
    """Exclusive upper bound on ingested_at for a given as-of date."""
    return datetime.combine(as_of + timedelta(days=1), time.min, tzinfo=ZoneInfo(timezone))


@dataclass(frozen=True)
class Reading:
    metric_code: str
    metric_date: date
    value: float
    unit: str
    ingested_at: datetime
    versions: int  # how many versions arrived before the cutoff

    @property
    def source_id(self) -> str:
        return band_source_id(self.metric_code, self.metric_date)


def band_source_id(metric_code: str, metric_date: date) -> str:
    return f"band:{metric_code}:{metric_date.isoformat()}"


async def latest_readings(
    db: AsyncSession,
    member_id: str,
    start: date,
    end: date,
    cutoff: datetime,
    metric_codes: list[str] | None = None,
) -> list[Reading]:
    conditions = [
        BandMetricRaw.member_id == member_id,
        BandMetricRaw.is_active,
        BandMetricRaw.metric_date >= start,
        BandMetricRaw.metric_date <= end,
        BandMetricRaw.ingested_at < cutoff,
    ]
    if metric_codes:
        conditions.append(BandMetricRaw.metric_code.in_(metric_codes))

    partition = (BandMetricRaw.metric_code, BandMetricRaw.metric_date)
    ranked = (
        select(
            BandMetricRaw.metric_code,
            BandMetricRaw.metric_date,
            BandMetricRaw.value,
            BandMetricRaw.unit,
            BandMetricRaw.ingested_at,
            func.row_number()
            .over(partition_by=partition, order_by=BandMetricRaw.ingested_at.desc())
            .label("rn"),
            func.count().over(partition_by=partition).label("versions"),
        )
        .where(and_(*conditions))
        .subquery()
    )
    stmt = (
        select(ranked).where(ranked.c.rn == 1).order_by(ranked.c.metric_date, ranked.c.metric_code)
    )
    return [
        Reading(
            metric_code=r.metric_code,
            metric_date=r.metric_date,
            value=r.value,
            unit=r.unit,
            ingested_at=r.ingested_at,
            versions=r.versions,
        )
        for r in (await db.execute(stmt))
    ]


async def count_late_rows(
    db: AsyncSession, member_id: str, start: date, end: date, cutoff: datetime
) -> int:
    """Rows for dates in range that arrived after the cutoff (ignored for this as-of)."""
    stmt = select(func.count()).where(
        BandMetricRaw.member_id == member_id,
        BandMetricRaw.is_active,
        BandMetricRaw.metric_date >= start,
        BandMetricRaw.metric_date <= end,
        BandMetricRaw.ingested_at >= cutoff,
    )
    return await db.scalar(stmt) or 0


async def coverage(
    db: AsyncSession, member_id: str, cutoff: datetime
) -> tuple[date | None, date | None]:
    stmt = select(func.min(BandMetricRaw.metric_date), func.max(BandMetricRaw.metric_date)).where(
        BandMetricRaw.member_id == member_id,
        BandMetricRaw.is_active,
        BandMetricRaw.ingested_at < cutoff,
    )
    first, last = (await db.execute(stmt)).one()
    return first, last


MAX_RANGE_DAYS = 92


class ToolInputError(ValueError):
    pass


@dataclass
class BandHistoryResult:
    start: date
    end: date
    coverage: tuple[date | None, date | None]
    readings: list[Reading]


async def get_band_history(
    db: AsyncSession,
    member: Member,
    as_of: date,
    metrics: list[str] | None,
    start: date,
    end: date,
    actor: str = "system:chat",
) -> BandHistoryResult:
    if end < start:
        raise ToolInputError("end must be on or after start")
    if (end - start).days + 1 > MAX_RANGE_DAYS:
        raise ToolInputError(f"range is limited to {MAX_RANGE_DAYS} days")
    end = min(end, as_of)
    cutoff = as_of_cutoff(as_of, member.timezone)
    readings = await latest_readings(db, member.id, start, end, cutoff, metrics or None)
    audit.log(
        db,
        actor=actor,
        member_id=member.id,
        action="band_history_lookup",
        detail={
            "metrics": metrics or "all",
            "range": [start.isoformat(), end.isoformat()],
            "rows": len(readings),
        },
    )
    return BandHistoryResult(start, end, await coverage(db, member.id, cutoff), readings)
