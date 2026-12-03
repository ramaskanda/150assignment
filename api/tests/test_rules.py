"""Unit tests for the Today rules engine (no database)."""

from datetime import UTC, date, datetime, timedelta

from app.band.crud import Reading
from app.today.rules import ActionKind, BandSnapshot, PlanTargets, evaluate

AS_OF = date(2026, 11, 27)  # a Friday
PLAN = PlanTargets(
    planned_session="Strength training, 45 min",
    sleep_hours_min=7,
    bedtime="22:45",
    steps_target=10000,
)


def r(code: str, day: date, value: float) -> Reading:
    return Reading(code, day, value, "x", datetime(2026, 11, 28, tzinfo=UTC), 1)


def d(offset: int) -> date:
    return AS_OF - timedelta(days=offset)


def healthy_night(day: date) -> list[Reading]:
    return [
        r("sleep_total_minutes", day, 450),
        r("heart_rate_variability", day, 50),
        r("resting_heart_rate", day, 60),
        r("skin_temperature", day, 33.6),
        r("blood_oxygen", day, 97),
    ]


def baseline(days: int = 7) -> list[Reading]:
    rows = []
    for i in range(1, days + 1):
        rows += healthy_night(d(i))
        rows.append(r("steps", d(i), 9000))
    return rows


def test_follow_plan_when_nothing_matches():
    snap = BandSnapshot(baseline() + healthy_night(AS_OF))
    out = evaluate(AS_OF, snap, PLAN)
    assert out.rule == 7 and out.kind == ActionKind.follow_plan
    assert "Strength training, 45 min" in out.headline


def test_rule_2_no_data_last_night_falls_back_to_plan():
    out = evaluate(AS_OF, BandSnapshot(baseline()), PLAN)
    assert out.rule == 2
    assert out.planned_session == "Strength training, 45 min"


def test_rule_3_short_sleep():
    night = healthy_night(AS_OF)
    night[0] = r("sleep_total_minutes", AS_OF, 312)
    out = evaluate(AS_OF, BandSnapshot(baseline() + night), PLAN)
    assert out.rule == 3
    assert "5 h 12 min" in out.detail
    assert "22:45" in out.detail


def test_rule_3_exactly_six_hours_is_not_short():
    night = healthy_night(AS_OF)
    night[0] = r("sleep_total_minutes", AS_OF, 360)
    assert evaluate(AS_OF, BandSnapshot(baseline() + night), PLAN).rule == 7


def test_rule_4_hrv_drop_over_20_percent():
    night = healthy_night(AS_OF)
    night[1] = r("heart_rate_variability", AS_OF, 39)  # 22% below 50
    out = evaluate(AS_OF, BandSnapshot(baseline() + night), PLAN)
    assert out.rule == 4
    assert "22%" in out.detail


def test_rule_4_exactly_20_percent_does_not_trigger():
    night = healthy_night(AS_OF)
    night[1] = r("heart_rate_variability", AS_OF, 40)
    assert evaluate(AS_OF, BandSnapshot(baseline() + night), PLAN).rule == 7


def test_rule_4_skipped_without_enough_baseline_nights():
    rows = [x for x in baseline() if x.metric_code != "heart_rate_variability"]
    rows += [r("heart_rate_variability", d(i), 50) for i in (1, 2, 3)]  # only 3 nights
    night = healthy_night(AS_OF)
    night[1] = r("heart_rate_variability", AS_OF, 20)
    out = evaluate(AS_OF, BandSnapshot(rows + night), PLAN)
    assert out.rule == 7
    assert any("HRV rule was skipped" in n for n in out.notes)


def test_rule_5_resting_heart_rate_rise():
    night = healthy_night(AS_OF)
    night[2] = r("resting_heart_rate", AS_OF, 67)  # +7 bpm
    out = evaluate(AS_OF, BandSnapshot(baseline() + night), PLAN)
    assert out.rule == 5 and out.kind == ActionKind.rest_day


def test_rule_5_skin_temperature_rise():
    night = healthy_night(AS_OF)
    night[3] = r("skin_temperature", AS_OF, 34.1)  # +0.5 °C
    assert evaluate(AS_OF, BandSnapshot(baseline() + night), PLAN).rule == 5


def test_rule_6_three_low_step_days():
    rows = [x for x in baseline() if x.metric_code != "steps"]
    rows += [r("steps", d(i), 3000) for i in (1, 2, 3)]
    out = evaluate(AS_OF, BandSnapshot(rows + healthy_night(AS_OF)), PLAN)
    assert out.rule == 6
    assert "3,000" in out.detail


def test_rule_6_missing_day_breaks_the_run():
    rows = [x for x in baseline() if x.metric_code != "steps"]
    rows += [r("steps", d(i), 3000) for i in (1, 3)]  # day 2 missing
    out = evaluate(AS_OF, BandSnapshot(rows + healthy_night(AS_OF)), PLAN)
    assert out.rule == 7
    assert any("day is missing" in n for n in out.notes)


def bp(day: date, sys: float, dia: float) -> list[Reading]:
    return [
        r("band_blood_pressure_systolic", day, sys),
        r("band_blood_pressure_diastolic", day, dia),
    ]


def test_rule_1_blood_pressure_three_days_in_a_week():
    rows = baseline() + healthy_night(AS_OF)
    rows += bp(d(1), 142, 85) + bp(d(3), 130, 91) + bp(d(6), 141, 80)
    out = evaluate(AS_OF, BandSnapshot(rows), PLAN)
    assert out.rule == 1
    assert out.headline == "Please speak to your physician"
    assert out.red_flags[0].urgency == "routine"


def test_two_high_bp_days_is_not_a_red_flag():
    rows = baseline() + healthy_night(AS_OF) + bp(d(1), 142, 85) + bp(d(2), 145, 92)
    assert evaluate(AS_OF, BandSnapshot(rows), PLAN).rule == 7


def test_single_reading_at_180_is_urgent():
    rows = baseline() + healthy_night(AS_OF) + bp(d(1), 182, 100)
    out = evaluate(AS_OF, BandSnapshot(rows), PLAN)
    assert out.rule == 1
    assert out.red_flags[0].urgency == "urgent"
    assert "seek urgent care" in out.detail


def test_blood_oxygen_below_92_on_two_nights():
    rows = baseline() + healthy_night(AS_OF)
    rows = [
        x for x in rows if not (x.metric_code == "blood_oxygen" and x.metric_date in (AS_OF, d(2)))
    ]
    rows += [r("blood_oxygen", AS_OF, 91), r("blood_oxygen", d(2), 90.5)]
    assert evaluate(AS_OF, BandSnapshot(rows), PLAN).rule == 1


def test_red_flag_beats_missing_data():
    rows = baseline() + bp(d(1), 150, 95) + bp(d(2), 150, 95) + bp(d(3), 150, 95)
    assert evaluate(AS_OF, BandSnapshot(rows), PLAN).rule == 1
