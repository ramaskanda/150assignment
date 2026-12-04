"""Band data a question needs, loaded by code from the classifier's request.

The classifier says *what* (metric, period such as "last_7_days", aggregate
such as "mean"); this module decides *which dates* and does the arithmetic, so
the answer model never calculates and never picks its own dates.

Dates follow the data guide:
- Overnight and sleep metrics are dated by the morning the night ended, so
  "last night" is the as-of date and "the last 7 days" is the 7 nights ending
  on it.
- Activity metrics belong to the calendar day and today has no row yet, so
  "latest" is yesterday and "the last 7 days" is the 7 complete days before
  today.

Missing days are never filled in: every calculated value says how many days
it is based on and which days are missing.
"""

from dataclasses import dataclass, field
from datetime import date, timedelta

from sqlalchemy.ext.asyncio import AsyncSession

from app.audit import crud as audit
from app.band import crud as band
from app.chat.context import Fact, reading_fact
from app.chat.llm import Aggregate, DataRequest, Period
from app.core.formatting import fmt_date, fmt_day_range, fmt_minutes, fmt_num
from app.members.models import Member

OVERNIGHT_METRICS = {
    "sleep_total_minutes",
    "sleep_deep_minutes",
    "sleep_light_minutes",
    "sleep_rem_minutes",
    "sleep_awake_minutes",
    "sleep_long_wake_up_count",
    "sleep_session_count",
    "heart_rate_variability",
    "resting_heart_rate",
    "skin_temperature",
    "blood_oxygen",
}

PERIOD_DAYS = {
    Period.last_7_days: 7,
    Period.last_14_days: 14,
    Period.last_30_days: 30,
}

# Daily rows are listed for ranges up to this long; longer ranges give the
# calculated value only, to keep the prompt small.
MAX_LISTED_DAYS = 31

AGGREGATE_LABEL = {
    Aggregate.mean: "average",
    Aggregate.min: "lowest",
    Aggregate.max: "highest",
    Aggregate.total: "total",
}


class PeriodError(ValueError):
    pass


def is_overnight(metric: str) -> bool:
    return metric in OVERNIGHT_METRICS


def latest_day(metric: str, as_of: date) -> date:
    """The most recent date a metric can have a complete value for."""
    return as_of if is_overnight(metric) else as_of - timedelta(days=1)


def resolve_period(req: DataRequest, as_of: date, coverage_start: date | None) -> tuple[date, date]:
    end = latest_day(req.metric, as_of)
    if req.period == Period.latest:
        return end, end
    if req.period in PERIOD_DAYS:
        return end - timedelta(days=PERIOD_DAYS[req.period] - 1), end
    if req.period == Period.previous_7_days:
        prev_end = end - timedelta(days=7)
        return prev_end - timedelta(days=6), prev_end
    if req.period == Period.all:
        start = end - timedelta(days=band.MAX_RANGE_DAYS - 1)
        if coverage_start and coverage_start > start:
            start = coverage_start
        return start, end
    # custom
    try:
        start = date.fromisoformat(req.start) if req.start else None
        last = date.fromisoformat(req.end) if req.end else start
    except ValueError as exc:
        raise PeriodError("dates must be YYYY-MM-DD") from exc
    if start is None or last is None:
        raise PeriodError("a custom period needs a start date")
    if last < start:
        start, last = last, start
    if start > as_of:
        raise PeriodError(f"it is after today ({fmt_date(as_of)})")
    last = min(last, as_of)
    if (last - start).days + 1 > band.MAX_RANGE_DAYS:
        raise PeriodError(f"ranges are limited to {band.MAX_RANGE_DAYS} days")
    return start, last


def _days(start: date, end: date) -> list[date]:
    return [start + timedelta(days=i) for i in range((end - start).days + 1)]


def _unit(readings: list[band.Reading]) -> str:
    unit = readings[0].unit if readings else ""
    return "min" if unit == "minutes" else unit


def format_value(metric: str, value: float, unit: str) -> str:
    if metric.endswith("_minutes"):
        return f"{fmt_num(value)} min ({fmt_minutes(value)})"
    if unit == "count":
        unit = "steps" if metric == "steps" else ""
    return f"{fmt_num(value)} {unit}".strip()


def metric_label(metric: str) -> str:
    return metric.replace("_", " ")


def aggregate_fact(
    metric: str,
    aggregate: Aggregate,
    start: date,
    end: date,
    readings: list[band.Reading],
) -> Fact:
    """A calculated value as a citable fact. Its text carries every number the
    answer may quote (value, days used, days expected)."""
    sid = f"calc:{aggregate.value}:{metric}:{start.isoformat()}:{end.isoformat()}"
    what = AGGREGATE_LABEL[aggregate]
    span = fmt_day_range(start, end)
    noun = "nights" if is_overnight(metric) else "days"
    label = f"Calculated {what} {metric_label(metric)}, {span}"
    days = _days(start, end)
    by_day = {r.metric_date: r for r in readings if start <= r.metric_date <= end}
    present = [by_day[d] for d in days if d in by_day]
    missing = [d for d in days if d not in by_day]

    if not present:
        text = f"No {metric_label(metric)} data for {span}, so there is nothing to calculate."
        return Fact(sid, label, end, text)

    values = [r.value for r in present]
    unit = _unit(present)
    if aggregate == Aggregate.mean:
        value_text = format_value(metric, sum(values) / len(values), unit)
    elif aggregate == Aggregate.total:
        value_text = format_value(metric, sum(values), unit)
    else:
        pick = (
            min(present, key=lambda r: r.value)
            if aggregate == Aggregate.min
            else max(present, key=lambda r: r.value)
        )
        value_text = f"{format_value(metric, pick.value, unit)} on {fmt_date(pick.metric_date)}"

    text = (
        f"{what.capitalize()} {metric_label(metric)} for {span}: {value_text}, "
        f"from {len(present)} of {len(days)} {noun} with data"
    )
    if missing:
        shown = ", ".join(fmt_date(d) for d in missing[:10])
        more = f" and {len(missing) - 10} more" if len(missing) > 10 else ""
        text += f"; no data for {shown}{more}"
    if aggregate == Aggregate.total and missing:
        text += " (missing days are not counted)"
    return Fact(sid, label, end, text + ".")


MIN_SPLIT_DAYS = 2  # per side, or there is nothing to compare
DEFAULT_SLEEP_TARGET_HOURS = 7.0  # primer: 7-9 h is the usual goal


def sleep_split_fact(
    metric: str,
    start: date,
    end: date,
    readings: list[band.Reading],
    sleep: list[band.Reading],
    target_hours: float | None,
) -> Fact:
    """The metric averaged after nights at or above the sleep target and after
    nights below it, pairing each day with the night that ended that morning
    (sleep and overnight metrics share the morning's date; activity on a day
    comes after that night). Descriptive only: it says so in its text."""
    sid = f"calc:by_sleep_target:{metric}:{start.isoformat()}:{end.isoformat()}"
    span = fmt_day_range(start, end)
    noun = "nights" if is_overnight(metric) else "days"
    label = f"Calculated {metric_label(metric)} by sleep, {span}"
    from_protocol = target_hours is not None
    target = target_hours if from_protocol else DEFAULT_SLEEP_TARGET_HOURS
    target_text = f"{fmt_num(target)} h" + (
        " (your protocol's sleep target)" if from_protocol else " (the usual goal)"
    )

    values = {r.metric_date: r.value for r in readings if start <= r.metric_date <= end}
    slept = {r.metric_date: r.value for r in sleep if start <= r.metric_date <= end}
    both = sorted(set(values) & set(slept))
    high = [values[d] for d in both if slept[d] >= target * 60]
    low = [values[d] for d in both if slept[d] < target * 60]
    unpaired = len(_days(start, end)) - len(both)
    unit = _unit(readings)

    if len(high) < MIN_SPLIT_DAYS or len(low) < MIN_SPLIT_DAYS:
        text = (
            f"{metric_label(metric).capitalize()} by sleep for {span}: not enough data to "
            f"compare. Needs at least {MIN_SPLIT_DAYS} {noun} on each side of {target_text}; "
            f"there were {len(high)} at or above it and {len(low)} below it "
            f"({unpaired} {noun} lacked sleep or {metric_label(metric)} data)."
        )
        return Fact(sid, label, end, text)

    text = (
        f"{metric_label(metric).capitalize()} by sleep for {span}: after the {len(high)} "
        f"nights with at least {target_text} of sleep it averaged "
        f"{format_value(metric, sum(high) / len(high), unit)}; after the {len(low)} nights "
        f"with less it averaged {format_value(metric, sum(low) / len(low), unit)}. "
        f"{unpaired} {noun} lacked sleep or {metric_label(metric)} data and are not counted. "
        "This compares the member's own days; it does not show that sleep causes the "
        "difference."
    )
    return Fact(sid, label, end, text)


@dataclass
class RequestedData:
    text: str = ""
    facts: dict[str, Fact] = field(default_factory=dict)
    resolved: list[dict] = field(default_factory=list)  # what was loaded, for the audit row


async def build_requested_data(
    db: AsyncSession,
    member: Member,
    as_of: date,
    requests: list[DataRequest],
    sleep_target_hours: float | None = None,
) -> RequestedData:
    """Loads exactly the requested Band data for this member (RLS applies too)."""
    out = RequestedData()
    if not requests:
        return out
    cutoff = band.as_of_cutoff(as_of, member.timezone)
    coverage_start, coverage_end = await band.coverage(db, member.id, cutoff)
    lines: list[str] = []

    for req in requests:
        entry: dict = {
            "metric": req.metric,
            "period": req.period.value,
            "aggregate": req.aggregate.value,
        }
        try:
            start, end = resolve_period(req, as_of, coverage_start)
        except PeriodError as exc:
            entry["error"] = str(exc)
            out.resolved.append(entry)
            lines.append(f"## {metric_label(req.metric)}: not available ({exc}).")
            continue

        readings = await band.latest_readings(db, member.id, start, end, cutoff, [req.metric])
        entry.update(start=start.isoformat(), end=end.isoformat(), rows=len(readings))
        out.resolved.append(entry)

        noun = "nights" if is_overnight(req.metric) else "days"
        lines.append(f"## {metric_label(req.metric)}, {fmt_day_range(start, end)}")
        if req.aggregate == Aggregate.by_sleep_target:
            if req.metric == "sleep_total_minutes":
                fact = aggregate_fact(req.metric, Aggregate.mean, start, end, readings)
            else:
                sleep = await band.latest_readings(
                    db, member.id, start, end, cutoff, ["sleep_total_minutes"]
                )
                fact = sleep_split_fact(req.metric, start, end, readings, sleep, sleep_target_hours)
            out.facts[fact.source_id] = fact
            lines.append(f"[{fact.source_id}] {fact.text}")
        elif req.aggregate != Aggregate.none:
            fact = aggregate_fact(req.metric, req.aggregate, start, end, readings)
            out.facts[fact.source_id] = fact
            lines.append(f"[{fact.source_id}] {fact.text}")

        listed_days = (end - start).days + 1
        if req.aggregate == Aggregate.none or listed_days <= MAX_LISTED_DAYS:
            for r in readings:
                fact = reading_fact(r)
                out.facts[fact.source_id] = fact
                lines.append(f"[{fact.source_id}] {fact.text}")
            have = {r.metric_date for r in readings}
            missing = [d for d in _days(start, end) if d not in have]
            if not readings:
                lines.append(f"No {metric_label(req.metric)} data on record for these {noun}.")
            elif missing:
                lines.append("Missing (no data): " + ", ".join(fmt_date(d) for d in missing) + ".")

    audit.log(
        db,
        actor="system:chat",
        member_id=member.id,
        action="band_history_lookup",
        detail={"requests": out.resolved},
    )
    if coverage_start:
        lines.append(
            f"Band data on record: {fmt_date(coverage_start)} to {fmt_date(coverage_end)}."
        )
    out.text = "\n".join(lines)
    return out
