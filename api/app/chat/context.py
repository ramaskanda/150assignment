"""Builds the member context sent to the model.

What goes in (one member only, no direct identifiers):
- a data summary saying what exists and what doesn't, so the model can say
  "not in your data" instead of guessing;
- today's rule result and computed values (averages, latest value + date),
  so the model quotes numbers instead of calculating them;
- the protocol, the latest two blood-test panels, YouAge, intake answers;
- the last N days of Band data, day by day.

Band data a question needs beyond that (older dates, averages, lowest or
highest values) is loaded by ``build_requested_data``: the classifier names
the metric, period and aggregate, and code resolves the exact dates and does
the arithmetic, so the model only quotes values.

Every fact carries a source id. The post-answer checks accept only ids that
appear here (or that a tool call returned in the same turn).
"""

from dataclasses import dataclass, field
from datetime import date, timedelta

from sqlalchemy.ext.asyncio import AsyncSession

from app.band import crud as band
from app.clinical import crud as clinical
from app.core.formatting import fmt_date, fmt_day_range, fmt_minutes, fmt_num
from app.members.models import Member
from app.today.schemas import TodayOut

# Intake fields not sent to the model: identifying or not health-relevant.
INTAKE_EXCLUDED = {"occupation", "wearable_consent"}

BAND_TABLE_CODES = [
    "sleep_total_minutes",
    "sleep_deep_minutes",
    "sleep_rem_minutes",
    "sleep_awake_minutes",
    "sleep_long_wake_up_count",
    "heart_rate_variability",
    "resting_heart_rate",
    "skin_temperature",
    "blood_oxygen",
    "steps",
    "active_minutes",
    "distance",
    "active_calories",
    "heart_rate",
    "band_stress",
    "band_blood_pressure_systolic",
    "band_blood_pressure_diastolic",
]


@dataclass(frozen=True)
class Fact:
    source_id: str
    label: str
    day: date | None
    text: str  # used for the numbers-must-match check
    # The clinical team's one-line interpretation (blood tests only). Answers
    # may quote it, word for word, and must not add their own.
    note: str | None = None


@dataclass
class MemberContext:
    member_id: str
    as_of: date
    text: str
    facts: dict[str, Fact] = field(default_factory=dict)
    band_window: tuple[date, date] | None = None
    band_coverage: tuple[date | None, date | None] = (None, None)


def _fmt_range(low: float | None, high: float | None) -> str:
    if low is None and high is None:
        return "none"
    if low is None:
        return f"≤ {fmt_num(high, 2)}"
    if high is None:
        return f"≥ {fmt_num(low, 2)}"
    return f"{fmt_num(low, 2)}–{fmt_num(high, 2)}"


async def build_member_context(
    db: AsyncSession, member: Member, as_of: date, today: TodayOut, daily_days: int
) -> MemberContext:
    facts: dict[str, Fact] = {}
    lines: list[str] = []

    def add(fact: Fact) -> None:
        facts[fact.source_id] = fact
        lines.append(f"[{fact.source_id}] {fact.text}")

    cutoff = band.as_of_cutoff(as_of, member.timezone)
    window_start = as_of - timedelta(days=daily_days - 1)
    cov_start, cov_end = await band.coverage(db, member.id, cutoff)

    protocol = await clinical.get_active_protocol(db, member.id)
    biomarkers = await clinical.list_biomarkers(db, member.id, measured_on_or_before=as_of)
    youage = await clinical.latest_youage(db, member.id)
    intake = await clinical.get_intake(db, member.id)

    panel_dates = sorted({b.measured_at for b in biomarkers}, reverse=True)[:2]

    lines.append(
        f"# Member record (pseudonymous). Today is {as_of.strftime('%A')} {fmt_date(as_of)}."
    )
    lines.append(f"Member: {member.gender or 'gender not recorded'}, age {member.age_years}.")
    lines.append("## Data available")
    if cov_start:
        older = (
            f"Older Band data ({fmt_day_range(cov_start, window_start - timedelta(days=1))}) "
            "exists and is provided under requested data when a question needs it."
            if cov_start < window_start
            else "There is no older Band data."
        )
        lines.append(
            f"- Band data exists from {fmt_date(cov_start)} to {fmt_date(cov_end)}. "
            f"Daily values below cover {fmt_day_range(max(window_start, cov_start), as_of)}. {older}"
        )
    else:
        lines.append("- No Band data on record.")
    lines.append(
        "- Blood tests: "
        + (", ".join(fmt_date(d) for d in panel_dates) if panel_dates else "none on record")
        + "."
    )
    lines.append(f"- YouAge: {fmt_date(youage.calculated_at) if youage else 'none on record'}.")
    lines.append(
        "- Not available: food logs, physician notes, genetics, anything about other people."
    )

    lines.append("## Today's action (decided by fixed rules, not by you)")
    add(
        Fact(
            "today:action",
            "Today's action",
            as_of,
            f"Rule {today.rule} ({today.rule_name}): {today.headline}. {today.detail}",
        )
    )
    for note in today.notes:
        lines.append(f"- Data note: {note}")

    if protocol:
        b = protocol.body
        pid = protocol.id
        lines.append(f"## Protocol {pid}, signed {fmt_date(protocol.issued_at)}")
        if protocol.synopsis:
            add(
                Fact(
                    f"protocol:{pid}:synopsis",
                    "Protocol synopsis",
                    protocol.issued_at,
                    protocol.synopsis,
                )
            )
        t = b.get("daily_targets") or {}
        add(
            Fact(
                f"protocol:{pid}:daily_targets",
                "Protocol daily targets",
                protocol.issued_at,
                f"Daily targets: sleep at least {t.get('sleep_hours_min')} h, bedtime "
                f"{t.get('bedtime')}, {t.get('steps')} steps, {t.get('active_minutes')} active minutes.",
            )
        )
        week = b.get("weekly_training") or {}
        add(
            Fact(
                f"protocol:{pid}:weekly_training",
                "Protocol weekly training",
                protocol.issued_at,
                "Weekly training: " + "; ".join(f"{d.title()}: {s}" for d, s in week.items()),
            )
        )
        if b.get("nutrition"):
            add(
                Fact(
                    f"protocol:{pid}:nutrition",
                    "Protocol nutrition",
                    protocol.issued_at,
                    "Nutrition: " + " ".join(b["nutrition"]),
                )
            )
        supplements = b.get("supplements") or []
        add(
            Fact(
                f"protocol:{pid}:supplements",
                "Protocol supplements",
                protocol.issued_at,
                "Supplements: "
                + (
                    "; ".join(
                        f"{s['name']}, {s['dose']}, {s['timing']} (reason: {s['reason']})"
                        for s in supplements
                    )
                    or "none"
                ),
            )
        )
        meds = b.get("medications") or []
        add(
            Fact(
                f"protocol:{pid}:medications",
                "Protocol medicines",
                protocol.issued_at,
                "Medicines: "
                + (
                    "; ".join(
                        f"{m['name']}, {m['dose']}. {m.get('note', '')}".strip() for m in meds
                    )
                    or "none prescribed in the protocol"
                ),
            )
        )
        for i, item in enumerate(b.get("interception") or []):
            add(
                Fact(
                    f"protocol:{pid}:interception:{i}",
                    f"Physician focus: {item['biomarker']}",
                    protocol.issued_at,
                    f"Physician is working on {item['biomarker']} ({fmt_num(item['value'], 2)} "
                    f"{item['unit']}): {item['reason']}. Follow-up: {item['follow_up']}.",
                )
            )
        if protocol.next_review:
            lines.append(f"Next physician review: {fmt_date(protocol.next_review)}.")
    else:
        lines.append("## Protocol\nNo signed protocol on record.")

    lines.append("## Blood tests (latest two panels)")
    for r in biomarkers:
        if r.measured_at not in panel_dates:
            continue
        value = r.value_text if r.value is None else fmt_num(r.value, 2)
        add(
            Fact(
                r.id,
                f"{r.biomarker_name} blood test",
                r.measured_at,
                f"{r.biomarker_name}: {value} {r.unit} on {fmt_date(r.measured_at)}; reference "
                f"{_fmt_range(r.ref_low, r.ref_high)}; optimal {_fmt_range(r.opt_low, r.opt_high)}; "
                f'status {r.status}. Clinical team note: "{r.interpretation}"',
                note=r.interpretation,
            )
        )

    if youage:
        yid = f"youage:{youage.calculated_at.isoformat() if youage.calculated_at else 'latest'}"
        lines.append("## YouAge (biological age, precomputed)")
        overall = (
            f"YouAge {fmt_num(youage.youage)} vs actual age {fmt_num(youage.chronological_age)}"
            if youage.youage is not None
            else f"YouAge pending: {youage.pending_reason or 'reason not given'}"
        )
        organs = "; ".join(
            f"{o['organ']}: "
            + (f"{fmt_num(o['organ_age'])}" if o.get("organ_age") is not None else "not scored")
            + f" ({o.get('explanation', '')})"
            for o in youage.organs
        )
        add(Fact(yid, "YouAge", youage.calculated_at, f"{overall}. Organ ages: {organs}"))

    if intake:
        lines.append('## Intake answers ("Not recorded" means unknown, not "no")')
        for key, value in intake.answers.items():
            if key in INTAKE_EXCLUDED:
                continue
            add(Fact(f"intake:{key}", f"Intake: {key.replace('_', ' ')}", None, f"{key}: {value}"))

    # Band, last N days
    readings = await band.latest_readings(
        db, member.id, window_start, as_of, cutoff, BAND_TABLE_CODES
    )
    lines.append(
        f"## Band daily values {fmt_day_range(window_start, as_of)} "
        "(sleep and overnight values are dated by the morning the night ended; '—' = missing)"
    )
    by_day: dict[date, dict[str, float]] = {}
    for r in readings:
        by_day.setdefault(r.metric_date, {})[r.metric_code] = r.value
        facts[r.source_id] = reading_fact(r)
    lines.append("source id pattern: band:<metric>:<date>")
    lines.append("date | " + " | ".join(BAND_TABLE_CODES))
    day = window_start
    while day <= as_of:
        values = by_day.get(day, {})
        cells = [fmt_num(values[c]) if c in values else "—" for c in BAND_TABLE_CODES]
        lines.append(f"{day.isoformat()} | " + " | ".join(cells))
        day += timedelta(days=1)

    return MemberContext(
        member_id=member.id,
        as_of=as_of,
        text="\n".join(lines),
        facts=facts,
        band_window=(window_start, as_of),
        band_coverage=(cov_start, cov_end),
    )


def reading_fact(r: band.Reading) -> Fact:
    """A Band reading as a citable fact. The text carries the raw value and the
    display form (e.g. 312 and "5 h 12 min") so either passes the number check."""
    unit = "min" if r.unit == "minutes" else r.unit
    shown = (
        fmt_minutes(r.value)
        if r.metric_code == "sleep_total_minutes"
        else f"{fmt_num(r.value)} {unit}"
    )
    return Fact(
        r.source_id,
        f"Band {r.metric_code.replace('_', ' ')}",
        r.metric_date,
        f"{r.metric_code} {fmt_num(r.value)} {shown} on {fmt_date(r.metric_date)}",
    )
