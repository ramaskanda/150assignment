"""Loader, duplicate/late-arrival handling and row-level security."""

from datetime import date

import pytest
from sqlalchemy import select, text
from sqlalchemy.exc import ProgrammingError

from app.band import crud as band
from app.band.models import BandMetricRaw
from app.clinical.models import BiomarkerResult
from app.core.database import SessionLocal, scope_to_member
from app.escalations.models import Escalation
from app.seed import load
from tests.conftest import SEED_DIR


def test_loader_drops_exact_duplicates_and_cleans_units(load_report):
    assert load_report.band_rows_in_file == 5052
    assert load_report.band_rows_inserted == 5037  # 15 exact re-sends dropped
    assert load_report.band_unit_mismatches == []
    assert load_report.biomarker_units_cleaned == 16


def test_loader_is_idempotent():
    with SessionLocal() as s:
        report = load(SEED_DIR, s)
    assert report.band_rows_inserted == 0
    assert all(v == 0 for v in report.counts.values())


def test_biomarker_unit_cleaned_but_raw_kept():
    with SessionLocal() as s:
        row = s.scalars(select(BiomarkerResult).where(BiomarkerResult.unit_raw == "'%")).first()
    assert row.unit == "%"


def test_latest_version_wins_and_late_rows_are_ignored():
    # MBR-002 steps on 25 Nov: 6336 (sent twice at 03:18Z), then 6437 at 09:18Z.
    with SessionLocal() as s:
        cutoff = band.as_of_cutoff(date(2026, 11, 27), "Asia/Kolkata")
        rows = band.latest_readings(
            s, "MBR-002", date(2026, 11, 25), date(2026, 11, 25), cutoff, ["steps"]
        )
    assert len(rows) == 1
    assert rows[0].value == 6437
    assert rows[0].versions == 2  # the exact duplicate never reached the table


def test_as_of_cutoff_uses_member_timezone():
    # MBR-001 HRV for 27 Nov was re-sent at 2026-11-28T00:17Z (05:47 IST on 28 Nov).
    with SessionLocal() as s:
        cutoff = band.as_of_cutoff(date(2026, 11, 27), "Asia/Kolkata")
        rows = band.latest_readings(
            s,
            "MBR-001",
            date(2026, 11, 27),
            date(2026, 11, 27),
            cutoff,
            ["heart_rate_variability"],
        )
        late = band.count_late_rows(s, "MBR-001", date(2026, 11, 27), date(2026, 11, 27), cutoff)
    assert rows[0].versions == 1
    assert late == 1


def test_rls_hides_other_members_rows_even_without_a_filter():
    with SessionLocal() as s:
        scope_to_member(s, "MBR-001")
        members = set(s.scalars(select(BandMetricRaw.member_id).distinct()))
        role = s.execute(text("SELECT current_user")).scalar()
    assert members == {"MBR-001"}
    assert role == "concierge_app"


def test_rls_blocks_writing_rows_for_another_member():
    with SessionLocal() as s:
        scope_to_member(s, "MBR-001")
        s.add(
            Escalation(
                member_id="MBR-002",
                physician_id="PHY-02",
                source="chat_code_check",
                category="symptom",
                urgency="routine",
                as_of_date=date(2026, 11, 27),
                reason="test",
            )
        )
        with pytest.raises(ProgrammingError):
            s.flush()


def test_app_role_cannot_modify_source_data():
    with SessionLocal() as s:
        scope_to_member(s, "MBR-001")
        with pytest.raises(ProgrammingError):
            s.execute(text("UPDATE band_metric_raw SET value = 0"))
