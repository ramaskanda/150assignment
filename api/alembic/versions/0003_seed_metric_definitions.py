"""Seed Band metric definitions (reference data)

Revision ID: 0003
Revises: 0002
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# code, display name, category, unit, date meaning
METRICS = [
    ("steps", "Steps", "activity", "count", "calendar_day"),
    ("distance", "Distance", "activity", "km", "calendar_day"),
    ("active_minutes", "Active minutes", "activity", "minutes", "calendar_day"),
    ("active_calories", "Active calories", "activity", "kcal", "calendar_day"),
    ("heart_rate", "Heart rate", "activity", "bpm", "calendar_day"),
    ("band_stress", "Stress score", "activity", "score", "calendar_day"),
    (
        "band_blood_pressure_systolic",
        "Blood pressure (systolic)",
        "activity",
        "mmHg",
        "calendar_day",
    ),
    (
        "band_blood_pressure_diastolic",
        "Blood pressure (diastolic)",
        "activity",
        "mmHg",
        "calendar_day",
    ),
    ("heart_rate_variability", "HRV", "overnight", "ms", "night_ending"),
    ("resting_heart_rate", "Resting heart rate", "overnight", "bpm", "night_ending"),
    ("skin_temperature", "Skin temperature", "overnight", "celsius", "night_ending"),
    ("blood_oxygen", "Blood oxygen", "overnight", "percent", "night_ending"),
    ("sleep_total_minutes", "Total sleep", "sleep", "minutes", "night_ending"),
    ("sleep_deep_minutes", "Deep sleep", "sleep", "minutes", "night_ending"),
    ("sleep_light_minutes", "Light sleep", "sleep", "minutes", "night_ending"),
    ("sleep_rem_minutes", "REM sleep", "sleep", "minutes", "night_ending"),
    ("sleep_awake_minutes", "Time awake", "sleep", "minutes", "night_ending"),
    ("sleep_long_wake_up_count", "Long wake-ups", "sleep", "count", "night_ending"),
    ("sleep_session_count", "Sleep sessions", "sleep", "sessions", "night_ending"),
]

metric_definitions = sa.table(
    "metric_definitions",
    sa.column("code", sa.String),
    sa.column("display_name", sa.String),
    sa.column("category", sa.String),
    sa.column("unit", sa.String),
    sa.column("date_meaning", sa.String),
)


def upgrade() -> None:
    op.bulk_insert(
        metric_definitions,
        [
            dict(code=c, display_name=n, category=cat, unit=u, date_meaning=dm)
            for c, n, cat, u, dm in METRICS
        ],
    )


def downgrade() -> None:
    op.execute("DELETE FROM metric_definitions")
