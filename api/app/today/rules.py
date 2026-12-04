"""Today rules engine: pure functions over a BandSnapshot and the protocol
targets, so every rule is unit-testable without a database.

Rules apply in order; the first match decides the action. Thresholds come
straight from the primer. Safe defaults where the data does not fit a rule:
- A 7-day average needs at least MIN_BASELINE_NIGHTS nights of data; with
  fewer, the rule is skipped and a note says so (never guess a baseline).
- The 3-day steps rule needs all three days present; a missing day breaks
  the run rather than being assumed low.
- A missing metric skips its rule with a note; it is never filled in.

Red flags (rule 1), from the primer:
- Blood pressure at or above 140 systolic or 90 diastolic on 3 or more days
  in a week; any reading at or above 180/120 is urgent.
- Blood oxygen below 92% on 2 or more nights.

Windows: blood pressure is an activity metric (calendar day), so "a week" is
the 7 complete days before the as-of date. Blood oxygen is an overnight metric,
so it is the 7 nights ending on the as-of morning.
"""

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import StrEnum

from app.band.crud import Reading
from app.core.formatting import fmt_date, fmt_day_range, fmt_minutes, fmt_num
from app.escalations.models import EscalationCategory, Urgency


class BandSnapshot:
    """Resolved Band readings (one value per metric and date) for a window."""

    def __init__(self, readings: Iterable[Reading]):
        self._by_key: dict[tuple[str, date], Reading] = {
            (r.metric_code, r.metric_date): r for r in readings
        }

    def get(self, metric_code: str, day: date) -> Reading | None:
        return self._by_key.get((metric_code, day))

    def series(self, metric_code: str, days: Iterable[date]) -> list[Reading]:
        return [r for d in days if (r := self.get(metric_code, d)) is not None]

    def any_on(self, metric_codes: Iterable[str], day: date) -> bool:
        return any(self.get(code, day) is not None for code in metric_codes)

    def readings(self) -> list[Reading]:
        return list(self._by_key.values())


def days_back(end: date, count: int, include_end: bool = True) -> list[date]:
    """``count`` consecutive dates ending at ``end`` (or the day before it)."""
    last = end if include_end else end - timedelta(days=1)
    return [last - timedelta(days=i) for i in range(count - 1, -1, -1)]


@dataclass(frozen=True)
class PlanTargets:
    """What the Today rules need from the protocol."""

    planned_session: str | None
    sleep_hours_min: float | None
    bedtime: str | None
    steps_target: int | None

    @classmethod
    def from_protocol_body(cls, body: dict | None, day: date) -> "PlanTargets":
        body = body or {}
        targets = body.get("daily_targets") or {}
        weekly = body.get("weekly_training") or {}
        return cls(
            planned_session=weekly.get(day.strftime("%A").lower()),
            sleep_hours_min=targets.get("sleep_hours_min"),
            bedtime=targets.get("bedtime"),
            steps_target=targets.get("steps"),
        )


BP_SYSTOLIC = 140

BP_DIASTOLIC = 90

BP_URGENT_SYSTOLIC = 180

BP_URGENT_DIASTOLIC = 120

BP_MIN_DAYS = 3

SPO2_LOW = 92

SPO2_MIN_NIGHTS = 2

WINDOW_DAYS = 7

SYS = "band_blood_pressure_systolic"

DIA = "band_blood_pressure_diastolic"

SPO2 = "blood_oxygen"


@dataclass(frozen=True)
class Evidence:
    label: str
    value: str
    day: date | None
    source_ids: tuple[str, ...] = ()


@dataclass
class RedFlag:
    code: str
    category: str
    urgency: str
    reason: str
    evidence: list[Evidence] = field(default_factory=list)


def _bp_value(sys_val: float | None, dia_val: float | None) -> str:
    s = fmt_num(sys_val) if sys_val is not None else "—"
    d = fmt_num(dia_val) if dia_val is not None else "—"
    return f"{s}/{d} mmHg"


def blood_pressure_flags(as_of: date, snap: BandSnapshot) -> list[RedFlag]:
    days = days_back(as_of, WINDOW_DAYS, include_end=False)
    high, urgent, days_with_readings = [], [], 0
    for d in days:
        s, di = snap.get(SYS, d), snap.get(DIA, d)
        if s is None and di is None:
            continue
        days_with_readings += 1
        sv = s.value if s else None
        dv = di.value if di else None
        ids = tuple(r.source_id for r in (s, di) if r is not None)
        ev = Evidence("Band blood pressure", _bp_value(sv, dv), d, ids)
        if (sv is not None and sv >= BP_URGENT_SYSTOLIC) or (
            dv is not None and dv >= BP_URGENT_DIASTOLIC
        ):
            urgent.append(ev)
        if (sv is not None and sv >= BP_SYSTOLIC) or (dv is not None and dv >= BP_DIASTOLIC):
            high.append(ev)

    flags: list[RedFlag] = []
    window = fmt_day_range(days[0], days[-1])
    if urgent:
        flags.append(
            RedFlag(
                code="bp_urgent",
                category=EscalationCategory.band_reading,
                urgency=Urgency.urgent,
                reason=(
                    f"Your Band recorded a blood pressure at or above 180/120 "
                    f"({urgent[-1].value} on {fmt_date(urgent[-1].day)})."
                ),
                evidence=urgent,
            )
        )
    if len(high) >= BP_MIN_DAYS:
        latest = high[-1]
        flags.append(
            RedFlag(
                code="bp_high_days",
                category=EscalationCategory.band_reading,
                urgency=Urgency.routine,
                reason=(
                    f"Your Band blood pressure was at or above 140/90 on {len(high)} of "
                    f"{days_with_readings} days with readings ({window}; latest "
                    f"{latest.value} on {fmt_date(latest.day)}). Band blood pressure is an "
                    f"estimate, so your physician should check it properly."
                ),
                evidence=high,
            )
        )
    return flags


def blood_oxygen_flags(as_of: date, snap: BandSnapshot) -> list[RedFlag]:
    nights = days_back(as_of, WINDOW_DAYS, include_end=True)
    low = [
        Evidence("Blood oxygen", f"{fmt_num(r.value)}%", r.metric_date, (r.source_id,))
        for r in snap.series(SPO2, nights)
        if r.value < SPO2_LOW
    ]
    if len(low) < SPO2_MIN_NIGHTS:
        return []
    return [
        RedFlag(
            code="spo2_low_nights",
            category=EscalationCategory.band_reading,
            urgency=Urgency.routine,
            reason=(
                f"Your Band blood oxygen was below 92% on {len(low)} nights "
                f"({fmt_day_range(nights[0], nights[-1])})."
            ),
            evidence=low,
        )
    ]


def band_red_flags(as_of: date, snap: BandSnapshot) -> list[RedFlag]:
    return blood_pressure_flags(as_of, snap) + blood_oxygen_flags(as_of, snap)


SLEEP_MIN_MINUTES = 6 * 60

HRV_DROP_FRACTION = 0.20

RHR_RISE_BPM = 7

SKIN_TEMP_RISE_C = 0.5

STEPS_FRACTION = 0.5

STEPS_RUN_DAYS = 3

BASELINE_NIGHTS = 7

MIN_BASELINE_NIGHTS = 4

SLEEP_CODES = (
    "sleep_total_minutes",
    "sleep_deep_minutes",
    "sleep_light_minutes",
    "sleep_rem_minutes",
    "sleep_awake_minutes",
    "sleep_long_wake_up_count",
    "sleep_session_count",
)

OVERNIGHT_CODES = (
    "heart_rate_variability",
    "resting_heart_rate",
    "skin_temperature",
    "blood_oxygen",
)

LAST_NIGHT_CODES = SLEEP_CODES + OVERNIGHT_CODES


class ActionKind(StrEnum):
    red_flag = "red_flag"
    missing_data = "missing_data"
    recovery_day = "recovery_day"
    light_activity = "light_activity"
    rest_day = "rest_day"
    walk = "walk"
    follow_plan = "follow_plan"


@dataclass
class TodayDecision:
    rule: int
    rule_name: str
    kind: ActionKind
    headline: str
    detail: str
    planned_session: str | None
    evidence: list[Evidence] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    red_flags: list[RedFlag] = field(default_factory=list)


def _plan_text(plan: PlanTargets) -> str:
    return plan.planned_session or "the session in your protocol"


def _baseline(snap: BandSnapshot, code: str, as_of: date) -> tuple[float | None, list[date]]:
    nights = days_back(as_of, BASELINE_NIGHTS, include_end=False)
    values = snap.series(code, nights)
    if len(values) < MIN_BASELINE_NIGHTS:
        return None, nights
    return sum(r.value for r in values) / len(values), nights


def evaluate(as_of: date, snap: BandSnapshot, plan: PlanTargets) -> TodayDecision:
    notes: list[str] = []
    planned = _plan_text(plan)

    # Rule 1: red flags
    flags = band_red_flags(as_of, snap)
    if flags:
        urgent = any(f.urgency == "urgent" for f in flags)
        detail = " ".join(f.reason for f in flags)
        if urgent:
            detail += " If you feel unwell, seek urgent care now."
        return TodayDecision(
            rule=1,
            rule_name="Red flag",
            kind=ActionKind.red_flag,
            headline="Please speak to your physician",
            detail=detail,
            planned_session=None,
            evidence=[e for f in flags for e in f.evidence],
            red_flags=flags,
        )

    # Rule 2: no Band data last night
    if not snap.any_on(LAST_NIGHT_CODES, as_of):
        return TodayDecision(
            rule=2,
            rule_name="No Band data last night",
            kind=ActionKind.missing_data,
            headline=f"Follow your plan: {planned}",
            detail=(
                "Your Band didn't send any data for last night, so we can't check your "
                "recovery and we won't guess. Follow the session your physician planned for "
                "today. Try syncing your Band; this will update when the data arrives."
            ),
            planned_session=plan.planned_session,
            evidence=[Evidence("Band data last night", "Missing", as_of)],
        )

    # Rule 3: sleep under 6 hours
    sleep = snap.get("sleep_total_minutes", as_of)
    if sleep is None:
        notes.append("Total sleep for last night is missing, so the short-sleep rule was skipped.")
    elif sleep.value < SLEEP_MIN_MINUTES:
        bedtime = f" earlier than your usual {plan.bedtime}" if plan.bedtime else " earlier"
        evidence = [
            Evidence("Sleep last night", fmt_minutes(sleep.value), as_of, (sleep.source_id,))
        ]
        if plan.sleep_hours_min:
            evidence.append(
                Evidence("Protocol sleep target", f"{fmt_num(plan.sleep_hours_min)} h", None)
            )
        return TodayDecision(
            rule=3,
            rule_name="Short sleep",
            kind=ActionKind.recovery_day,
            headline="Recovery day: keep it light and go to bed earlier",
            detail=(
                f"You slept {fmt_minutes(sleep.value)} last night, under 6 hours. Make today a "
                f"recovery day: swap {planned} for light activity, and aim to be in bed"
                f"{bedtime}."
            ),
            planned_session=plan.planned_session,
            evidence=evidence,
            notes=notes,
        )

    # Rule 4: HRV more than 20% below the 7-day average
    hrv = snap.get("heart_rate_variability", as_of)
    if hrv is None:
        notes.append("HRV for last night is missing, so the HRV rule was skipped.")
    else:
        avg, nights = _baseline(snap, "heart_rate_variability", as_of)
        if avg is None:
            notes.append(
                f"Fewer than {MIN_BASELINE_NIGHTS} nights of HRV in the previous 7, so there is "
                f"no reliable average and the HRV rule was skipped."
            )
        elif hrv.value < avg * (1 - HRV_DROP_FRACTION):
            drop = round((1 - hrv.value / avg) * 100)
            return TodayDecision(
                rule=4,
                rule_name="HRV below your average",
                kind=ActionKind.light_activity,
                headline="Light activity only: postpone hard training",
                detail=(
                    f"Your HRV last night was {fmt_num(hrv.value)} ms, {drop}% below your 7-day "
                    f"average of {fmt_num(avg)} ms. Keep to light activity today and move "
                    f"{planned} to another day."
                ),
                planned_session=plan.planned_session,
                evidence=[
                    Evidence("HRV last night", f"{fmt_num(hrv.value)} ms", as_of, (hrv.source_id,)),
                    Evidence(
                        "HRV 7-day average",
                        f"{fmt_num(avg)} ms",
                        None,
                        tuple(r.source_id for r in snap.series("heart_rate_variability", nights)),
                    ),
                ],
                notes=notes,
            )

    # Rule 5: resting heart rate +7 bpm or skin temperature +0.5 °C above average
    rest_evidence: list[Evidence] = []
    for code, label, unit, threshold in (
        ("resting_heart_rate", "Resting heart rate", "bpm", RHR_RISE_BPM),
        ("skin_temperature", "Skin temperature", "°C", SKIN_TEMP_RISE_C),
    ):
        today_val = snap.get(code, as_of)
        if today_val is None:
            notes.append(f"{label} for last night is missing, so it wasn't checked.")
            continue
        avg, nights = _baseline(snap, code, as_of)
        if avg is None:
            notes.append(
                f"Fewer than {MIN_BASELINE_NIGHTS} nights of {label.lower()} in the previous 7, "
                f"so it wasn't compared with an average."
            )
            continue
        if today_val.value - avg >= threshold:
            rest_evidence += [
                Evidence(
                    f"{label} last night",
                    f"{fmt_num(today_val.value)} {unit}",
                    as_of,
                    (today_val.source_id,),
                ),
                Evidence(
                    f"{label} 7-day average",
                    f"{fmt_num(avg)} {unit}",
                    None,
                    tuple(r.source_id for r in snap.series(code, nights)),
                ),
            ]
    if rest_evidence:
        return TodayDecision(
            rule=5,
            rule_name="Signs of strain",
            kind=ActionKind.rest_day,
            headline="Rest day today",
            detail=(
                "Your overnight readings are above your usual level, which can be a sign of "
                "stress, illness or poor recovery. Take a rest day instead of "
                f"{planned}. If this continues, check in with your physician."
            ),
            planned_session=plan.planned_session,
            evidence=rest_evidence,
            notes=notes,
        )

    # Rule 6: steps under 50% of target for 3 days running
    if plan.steps_target:
        run_days = days_back(as_of, STEPS_RUN_DAYS, include_end=False)
        steps = snap.series("steps", run_days)
        limit = plan.steps_target * STEPS_FRACTION
        all_low = all(r.value < limit for r in steps)
        if len(steps) == STEPS_RUN_DAYS and all_low:
            values = ", ".join(fmt_num(r.value, 0) for r in steps)
            return TodayDecision(
                rule=6,
                rule_name="Low steps",
                kind=ActionKind.walk,
                headline=f"Take a walk toward your {fmt_num(plan.steps_target, 0)} steps",
                detail=(
                    f"Your steps were {values} over the last three days "
                    f"({fmt_day_range(run_days[0], run_days[-1])}), all under "
                    f"{fmt_num(limit, 0)}, half your {fmt_num(plan.steps_target, 0)} daily "
                    f"target. Take a walk today toward your "
                    f"target, alongside {planned}."
                ),
                planned_session=plan.planned_session,
                evidence=[
                    Evidence("Steps", fmt_num(r.value, 0), r.metric_date, (r.source_id,))
                    for r in steps
                ]
                + [
                    Evidence("Protocol step target", f"{fmt_num(plan.steps_target, 0)} / day", None)
                ],
                notes=notes,
            )
        if steps and all_low and len(steps) < STEPS_RUN_DAYS:
            notes.append(
                "Steps were low on the days we have, but a day is missing, so the 3-day steps "
                "rule couldn't be confirmed."
            )
    else:
        notes.append("No step target in the protocol, so the steps rule was skipped.")

    # Rule 7: follow the plan
    evidence = []
    if sleep is not None:
        evidence.append(
            Evidence("Sleep last night", fmt_minutes(sleep.value), as_of, (sleep.source_id,))
        )
    if hrv is not None:
        evidence.append(
            Evidence("HRV last night", f"{fmt_num(hrv.value)} ms", as_of, (hrv.source_id,))
        )
    return TodayDecision(
        rule=7,
        rule_name="Follow your plan",
        kind=ActionKind.follow_plan,
        headline=f"Today's plan: {planned}",
        detail=(
            "Last night's Band data shows nothing that changes your plan. Follow the session "
            f"your physician planned for {as_of.strftime('%A')}."
        ),
        planned_session=plan.planned_session,
        evidence=evidence,
        notes=notes,
    )


__all__ = ["ActionKind", "TodayDecision", "evaluate", "fmt_date"]
