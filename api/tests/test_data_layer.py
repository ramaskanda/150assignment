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
from app.members.models import MemberIdentity
from app.seed import load
from tests.conftest import SEED_DIR


def test_loader_drops_exact_duplicates_and_cleans_units(load_report):
    assert load_report.band_rows_in_file == 5052
    assert load_report.band_rows_inserted == 5037  # 15 exact re-sends dropped
    assert load_report.band_unit_mismatches == []
    assert load_report.biomarker_units_cleaned == 16


async def test_loader_is_idempotent():
    async with SessionLocal() as s:
        report = await load(SEED_DIR, s)
    assert report.band_rows_inserted == 0
    assert all(v == 0 for v in report.counts.values())


async def test_biomarker_unit_cleaned_but_raw_kept():
    async with SessionLocal() as s:
        row = (
            await s.scalars(select(BiomarkerResult).where(BiomarkerResult.unit_raw == "'%"))
        ).first()
    assert row.unit == "%"


async def test_latest_version_wins_and_late_rows_are_ignored():
    # MBR-002 steps on 25 Nov: 6336 (sent twice at 03:18Z), then 6437 at 09:18Z.
    async with SessionLocal() as s:
        cutoff = band.as_of_cutoff(date(2026, 11, 27), "Asia/Kolkata")
        rows = await band.latest_readings(
            s, "MBR-002", date(2026, 11, 25), date(2026, 11, 25), cutoff, ["steps"]
        )
    assert len(rows) == 1
    assert rows[0].value == 6437
    assert rows[0].versions == 2  # the exact duplicate never reached the table


async def test_as_of_cutoff_uses_member_timezone():
    # MBR-001 HRV for 27 Nov was re-sent at 2026-11-28T00:17Z (05:47 IST on 28 Nov).
    day = date(2026, 11, 27)
    async with SessionLocal() as s:
        cutoff = band.as_of_cutoff(day, "Asia/Kolkata")
        rows = await band.latest_readings(
            s, "MBR-001", day, day, cutoff, ["heart_rate_variability"]
        )
        late = await band.count_late_rows(s, "MBR-001", day, day, cutoff)
    assert rows[0].versions == 1
    assert late == 1


async def test_rls_hides_other_members_rows_even_without_a_filter():
    async with SessionLocal() as s:
        scope_to_member(s, "MBR-001")
        members = set(await s.scalars(select(BandMetricRaw.member_id).distinct()))
        role = await s.scalar(text("SELECT current_user"))
    assert members == {"MBR-001"}
    assert role == "concierge_app"


async def test_rls_scope_survives_commit():
    # The scope is re-applied at the start of every transaction, not just the first.
    async with SessionLocal() as s:
        scope_to_member(s, "MBR-002")
        await s.scalar(text("SELECT 1"))
        await s.commit()
        members = set(await s.scalars(select(BandMetricRaw.member_id).distinct()))
    assert members == {"MBR-002"}


async def test_rls_blocks_writing_rows_for_another_member():
    async with SessionLocal() as s:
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
            await s.flush()


async def test_app_role_cannot_modify_source_data():
    async with SessionLocal() as s:
        scope_to_member(s, "MBR-001")
        with pytest.raises(ProgrammingError):
            await s.execute(text("UPDATE band_metric_raw SET value = 0"))


async def test_rls_hides_other_members_names():
    # The chat no longer needs other members' names, so the scoped role can't read them.
    async with SessionLocal() as s:
        scope_to_member(s, "MBR-003")
        names = (await s.execute(select(MemberIdentity.member_id, MemberIdentity.first_name))).all()
    assert names == [("MBR-003", "Vikram")]


async def test_member_switcher_still_lists_everyone_unscoped():
    async with SessionLocal() as s:
        count = len((await s.execute(select(MemberIdentity.member_id))).all())
    assert count == 5


def test_connect_retries_a_dropped_connection(monkeypatch):
    import asyncio

    import psycopg

    from app.core import database

    real = psycopg.AsyncConnection.connect
    calls = {"n": 0}

    async def flaky(conninfo, **kw):
        calls["n"] += 1
        if calls["n"] < 3:
            raise psycopg.OperationalError("server closed the connection unexpectedly")
        return await real(conninfo, **kw)

    monkeypatch.setattr(psycopg.AsyncConnection, "connect", flaky)
    monkeypatch.setattr(database, "CONNECT_BACKOFF_SECONDS", 0)

    async def go():
        conn = await database._connect()
        await conn.close()

    asyncio.run(go())
    assert calls["n"] == 3
