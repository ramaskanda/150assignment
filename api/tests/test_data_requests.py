"""Code-side data loading: period -> exact dates, and aggregates.

"Today" is Fri 27 Nov 2026. "Last week" means the last 7 days:
- sleep and overnight metrics: the 7 nights ending on the morning of 27 Nov
  (21-27 Nov), because they are dated by the morning the night ended;
- activity metrics: the 7 complete days before today (20-26 Nov), because
  today has no activity row yet.
"""

from datetime import UTC, date, datetime

import pytest

from app.band.crud import Reading
from app.chat.data import PeriodError, aggregate_fact, build_requested_data, resolve_period
from app.chat.llm import Aggregate, DataRequest, Period
from app.chat.safety import check_answer
from app.core.database import SessionLocal, scope_to_member
from app.members import crud as members

AS_OF = date(2026, 11, 27)


def req(metric, period, aggregate=Aggregate.none, start=None, end=None):
    return DataRequest(metric, Period(period), Aggregate(aggregate), start, end)


@pytest.mark.parametrize(
    "metric, period, expected",
    [
        ("sleep_total_minutes", "latest", (date(2026, 11, 27), date(2026, 11, 27))),
        ("steps", "latest", (date(2026, 11, 26), date(2026, 11, 26))),
        ("sleep_total_minutes", "last_7_days", (date(2026, 11, 21), date(2026, 11, 27))),
        ("heart_rate_variability", "last_7_days", (date(2026, 11, 21), date(2026, 11, 27))),
        ("steps", "last_7_days", (date(2026, 11, 20), date(2026, 11, 26))),
        ("band_blood_pressure_systolic", "last_7_days", (date(2026, 11, 20), date(2026, 11, 26))),
        ("sleep_total_minutes", "previous_7_days", (date(2026, 11, 14), date(2026, 11, 20))),
        ("steps", "previous_7_days", (date(2026, 11, 13), date(2026, 11, 19))),
        ("steps", "last_30_days", (date(2026, 10, 28), date(2026, 11, 26))),
    ],
)
def test_periods_resolve_by_metric_type(metric, period, expected):
    assert resolve_period(req(metric, period), AS_OF, None) == expected


def test_all_starts_at_coverage():
    got = resolve_period(req("steps", "all"), AS_OF, date(2026, 9, 29))
    assert got == (date(2026, 9, 29), date(2026, 11, 26))


def test_custom_period_is_clamped_to_today():
    got = resolve_period(req("steps", "custom", start="2026-11-20", end="2026-12-05"), AS_OF, None)
    assert got == (date(2026, 11, 20), AS_OF)


@pytest.mark.parametrize(
    "start, end, message",
    [
        ("2026-12-01", "2026-12-02", "after today"),
        ("last week", None, "YYYY-MM-DD"),
        (None, None, "start date"),
        ("2026-01-01", "2026-11-27", "92 days"),
    ],
)
def test_bad_custom_periods_are_refused_not_guessed(start, end, message):
    with pytest.raises(PeriodError, match=message):
        resolve_period(req("steps", "custom", start=start, end=end), AS_OF, None)


def reading(day, value, metric="sleep_total_minutes", unit="minutes"):
    return Reading(metric, day, value, unit, datetime(2026, 11, 28, tzinfo=UTC), 1)


def test_mean_says_how_many_days_and_which_are_missing():
    readings = [
        reading(date(2026, 11, 21), 400),
        reading(date(2026, 11, 22), 420),
        reading(date(2026, 11, 24), 380),
        reading(date(2026, 11, 26), 410),
        reading(date(2026, 11, 27), 312),
    ]
    fact = aggregate_fact(
        "sleep_total_minutes", Aggregate.mean, date(2026, 11, 21), date(2026, 11, 27), readings
    )
    assert fact.source_id == "calc:mean:sleep_total_minutes:2026-11-21:2026-11-27"
    assert "384.4 min (6 h 24 min)" in fact.text
    assert "from 5 of 7 nights with data" in fact.text
    assert "no data for 23 Nov 2026, 25 Nov 2026" in fact.text
    # An answer quoting it passes the number check.
    answer = "Your average sleep for 21-27 Nov 2026 was 6 h 24 min, from 5 of 7 nights."
    assert check_answer(answer, [fact.source_id], {fact.source_id: fact}).passed


def test_min_and_max_name_the_day():
    readings = [
        reading(date(2026, 11, 24), 3669, "steps", "count"),
        reading(date(2026, 11, 25), 3409, "steps", "count"),
        reading(date(2026, 11, 26), 3296, "steps", "count"),
    ]
    low = aggregate_fact("steps", Aggregate.min, date(2026, 11, 24), date(2026, 11, 26), readings)
    assert "3,296 steps on 26 Nov 2026" in low.text
    total = aggregate_fact(
        "steps", Aggregate.total, date(2026, 11, 20), date(2026, 11, 26), readings
    )
    assert "10,374" in total.text and "missing days are not counted" in total.text


def test_no_data_gives_no_number():
    fact = aggregate_fact(
        "resting_heart_rate", Aggregate.mean, date(2026, 11, 21), date(2026, 11, 27), []
    )
    assert "nothing to calculate" in fact.text


async def test_requested_data_is_loaded_for_this_member_only():
    async with SessionLocal() as db:
        scope_to_member(db, "MBR-004")
        member = await members.get_member(db, "MBR-004")
        data = await build_requested_data(
            db,
            member,
            AS_OF,
            [
                req("sleep_total_minutes", "last_7_days", "mean"),
                req("steps", "custom", start="2026-10-01"),
            ],
        )
        await db.rollback()
    calc = "calc:mean:sleep_total_minutes:2026-11-21:2026-11-27"
    assert calc in data.facts
    assert "band:steps:2026-10-01" in data.facts
    assert data.resolved[0] == {
        "metric": "sleep_total_minutes",
        "period": "last_7_days",
        "aggregate": "mean",
        "start": "2026-11-21",
        "end": "2026-11-27",
        "rows": data.resolved[0]["rows"],
    }
    assert f"[{calc}]" in data.text


def test_sleep_split_compares_own_days_and_says_it_is_not_cause():
    from app.chat.data import sleep_split_fact

    days = [date(2026, 11, d) for d in range(21, 28)]
    sleep_minutes = [480, 450, 300, 330, 470, None, 312]
    hrv = [56.0, 54.0, 44.0, 46.0, 58.0, 50.0, 41.8]
    sleep = [reading(d, m) for d, m in zip(days, sleep_minutes, strict=True) if m]
    values = [reading(d, v, "heart_rate_variability", "ms") for d, v in zip(days, hrv, strict=True)]
    fact = sleep_split_fact(
        "heart_rate_variability", days[0], days[-1], values, sleep, target_hours=7
    )
    assert fact.source_id == "calc:by_sleep_target:heart_rate_variability:2026-11-21:2026-11-27"
    assert "after the 3 nights with at least 7 h (your protocol's sleep target)" in fact.text
    assert "averaged 56 ms" in fact.text  # (56 + 54 + 58) / 3
    assert "after the 3 nights with less it averaged 43.9 ms" in fact.text  # (44 + 46 + 41.8) / 3
    assert "1 nights lacked sleep" in fact.text
    assert "does not show that sleep causes" in fact.text


def test_sleep_split_needs_two_days_each_side():
    from app.chat.data import sleep_split_fact

    day = date(2026, 11, 27)
    fact = sleep_split_fact(
        "heart_rate_variability",
        day,
        day,
        [reading(day, 41.8, "heart_rate_variability", "ms")],
        [reading(day, 312)],
        target_hours=None,
    )
    assert "not enough data to compare" in fact.text
    assert "7 h (the usual goal)" in fact.text
