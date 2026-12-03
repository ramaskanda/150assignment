"""Load the synthetic data pack into Postgres.

Idempotent: every insert is ON CONFLICT DO NOTHING, so it can run on every
deploy. Runs as the owner role (not member-scoped), so RLS does not apply.

Cleaning applied here, all reported in the summary:
- Band rows that are exact re-sends (same member, metric, date, ingested_at)
  are dropped by the unique constraint. Re-sends with a later ingested_at
  are kept: the reader picks the newest version as of a given date.
- Band rows whose unit does not match the metric definition are skipped.
- Biomarker units are trimmed of stray quotes ("'%" -> "%"); the original is
  kept in unit_raw.

Usage:  python -m app.seed [path-to-json-folder]
"""

import asyncio
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.band.models import BandMetricRaw, MetricDefinition
from app.clinical.models import BiomarkerResult, IntakeAnswers, LabDocument, Protocol, YouAgeScore
from app.core.config import get_settings
from app.core.database import SessionLocal
from app.members.models import Consent, Member, MemberIdentity, Physician

INTAKE_CONSENT_FIELD = "wearable_consent"


@dataclass
class LoadReport:
    counts: dict[str, int] = field(default_factory=dict)
    band_rows_in_file: int = 0
    band_rows_inserted: int = 0
    band_unit_mismatches: list[str] = field(default_factory=list)
    biomarker_units_cleaned: int = 0

    def summary(self) -> str:
        lines = [f"{k}: {v}" for k, v in self.counts.items()]
        lines.append(
            f"band rows: {self.band_rows_in_file} in files, {self.band_rows_inserted} inserted, "
            f"{self.band_rows_in_file - self.band_rows_inserted - len(self.band_unit_mismatches)} "
            f"exact duplicates or already loaded, "
            f"{len(self.band_unit_mismatches)} skipped for unit mismatch"
        )
        lines.append(f"biomarker units cleaned: {self.biomarker_units_cleaned}")
        return "\n".join(lines)


def _read(folder: Path, name: str) -> Any:
    return json.loads((folder / name).read_text(encoding="utf-8"))


async def _upsert(session: AsyncSession, model, rows: list[dict], report: LoadReport) -> None:
    if not rows:
        return
    before = await session.scalar(select(func.count()).select_from(model)) or 0
    # One compiled statement + a list of rows: SQLAlchemy batches it (insertmanyvalues).
    await session.execute(insert(model.__table__).on_conflict_do_nothing(), rows)
    after = await session.scalar(select(func.count()).select_from(model)) or 0
    report.counts[model.__tablename__] = report.counts.get(model.__tablename__, 0) + after - before


def clean_unit(unit: str) -> str:
    return unit.strip().strip("'\"`").strip()


async def load(folder: Path, session: AsyncSession) -> LoadReport:
    report = LoadReport()

    people = _read(folder, "members.json")
    await _upsert(
        session,
        Physician,
        [
            dict(id=p["physician_id"], name=p["name"], specialisation=p.get("specialisation"))
            for p in people["physicians"]
        ],
        report,
    )
    await _upsert(
        session,
        Member,
        [
            dict(
                id=m["member_id"],
                physician_id=m["primary_physician_id"],
                band_id=m["band_id"],
                gender=m.get("gender"),
                age_years=m.get("age"),
                height_cm=m.get("height_cm"),
                program_start=m["program_start_date"],
            )
            for m in people["members"]
        ],
        report,
    )
    await _upsert(
        session,
        MemberIdentity,
        [
            dict(
                member_id=m["member_id"],
                first_name=m["first_name"],
                last_name=m["last_name"],
                city=m.get("city"),
            )
            for m in people["members"]
        ],
        report,
    )

    # Band metrics
    expected_unit = dict(
        (await session.execute(select(MetricDefinition.code, MetricDefinition.unit))).all()
    )
    band_rows: list[dict] = []
    for fname in ("band_daily_metrics.json", "band_sleep_metrics.json"):
        for r in _read(folder, fname)["rows"]:
            report.band_rows_in_file += 1
            if expected_unit.get(r["metric_code"]) != r["unit"]:
                report.band_unit_mismatches.append(
                    f"{r['member_id']} {r['metric_date']} {r['metric_code']} unit={r['unit']}"
                )
                continue
            band_rows.append(
                dict(
                    member_id=r["member_id"],
                    band_id=r["band_id"],
                    metric_code=r["metric_code"],
                    metric_date=r["metric_date"],
                    value=r["metric_value"],
                    unit=r["unit"],
                    sample_count=r.get("sample_count"),
                    ingested_at=r["ingested_at"],
                )
            )
    before = await session.scalar(select(func.count()).select_from(BandMetricRaw)) or 0
    await session.execute(insert(BandMetricRaw.__table__).on_conflict_do_nothing(), band_rows)
    after = await session.scalar(select(func.count()).select_from(BandMetricRaw)) or 0
    report.band_rows_inserted = after - before

    # Biomarkers
    bio = _read(folder, "biomarker_results.json")
    await _upsert(
        session,
        LabDocument,
        [
            dict(
                id=d["document_id"],
                member_id=d["member_id"],
                doc_type=d.get("type"),
                filename=d.get("filename"),
                uploaded_at=d.get("uploaded_at"),
            )
            for d in bio["documents"]
        ],
        report,
    )
    bio_rows = []
    for r in bio["results"]:
        unit = clean_unit(r["unit"])
        if unit != r["unit"]:
            report.biomarker_units_cleaned += 1
        ref, opt = r.get("reference_range") or {}, r.get("optimal_range") or {}
        bio_rows.append(
            dict(
                id=r["result_id"],
                member_id=r["member_id"],
                document_id=r.get("document_id"),
                biomarker_name=r["biomarker_name"],
                category=r.get("category"),
                value=r.get("value"),
                value_text=r.get("value_text"),
                unit=unit,
                unit_raw=r["unit"],
                measured_at=r["measured_at"],
                ref_low=ref.get("low"),
                ref_high=ref.get("high"),
                opt_low=opt.get("low"),
                opt_high=opt.get("high"),
                status=r["status"],
                interpretation=r["interpretation"],
            )
        )
    await _upsert(session, BiomarkerResult, bio_rows, report)

    # YouAge: one row per (member, calculated_at); skip if already present.
    existing_youage = set(
        (await session.execute(select(YouAgeScore.member_id, YouAgeScore.calculated_at))).all()
    )
    youage_rows = []
    for s in _read(folder, "youage.json")["scores"]:
        calc = datetime.fromisoformat(s["calculated_at"]).date() if s.get("calculated_at") else None
        if (s["member_id"], calc) in existing_youage:
            continue
        youage_rows.append(
            dict(
                member_id=s["member_id"],
                calculated_at=calc,
                chronological_age=s.get("chronological_age"),
                youage=s.get("youage"),
                status=s.get("status", "complete"),
                pending_reason=s.get("pending_reason"),
                organs=s.get("organs", []),
            )
        )
    await _upsert(session, YouAgeScore, youage_rows, report)

    # Protocols
    body_keys = (
        "daily_targets",
        "weekly_training",
        "nutrition",
        "supplements",
        "medications",
        "interception",
    )
    await _upsert(
        session,
        Protocol,
        [
            dict(
                id=p["plan_id"],
                member_id=p["member_id"],
                signed_by=p["signed_by"],
                status=p["status"],
                issued_at=p["issued_at"],
                next_review=p.get("next_review"),
                synopsis=p.get("synopsis"),
                body={k: p.get(k) for k in body_keys},
            )
            for p in _read(folder, "protocols.json")["protocols"]
        ],
        report,
    )

    # Intake answers and consent
    sheets = _read(folder, "case_sheets.json")["case_sheets"]
    await _upsert(
        session,
        IntakeAnswers,
        [
            dict(member_id=c["member_id"], answers={k: v for k, v in c.items() if k != "member_id"})
            for c in sheets
        ],
        report,
    )
    program_start = dict((await session.execute(select(Member.id, Member.program_start))).all())
    await _upsert(
        session,
        Consent,
        [
            dict(
                member_id=c["member_id"],
                consent_type="wearable_data",
                granted=str(c.get(INTAKE_CONSENT_FIELD, "")).strip().lower() == "yes",
                recorded_at=datetime.combine(program_start[c["member_id"]], datetime.min.time()),
                source="intake",
            )
            for c in sheets
        ],
        report,
    )

    await session.commit()
    return report


async def _run(folder: Path) -> LoadReport:
    async with SessionLocal() as session:
        return await load(folder, session)


def main(argv: list[str]) -> None:
    folder = Path(argv[1] if len(argv) > 1 else get_settings().seed_data_path)
    report = asyncio.run(_run(folder))
    print(report.summary())
    for line in report.band_unit_mismatches:
        print("unit mismatch:", line)


if __name__ == "__main__":
    main(sys.argv)
