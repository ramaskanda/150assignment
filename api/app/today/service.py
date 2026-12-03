from datetime import date, timedelta

from sqlalchemy.ext.asyncio import AsyncSession

from app.audit import crud as audit
from app.band import crud as band
from app.clinical import crud as clinical
from app.core.formatting import fmt_date
from app.core.schemas import EvidenceOut
from app.escalations import crud as escalations
from app.escalations.models import Escalation, EscalationSource
from app.escalations.schemas import escalation_out
from app.members.models import Member
from app.today.rules import (
    BASELINE_NIGHTS,
    LAST_NIGHT_CODES,
    BandSnapshot,
    PlanTargets,
    TodayDecision,
    evaluate,
)
from app.today.schemas import RedFlagOut, TodayOut

# Enough history for the 7-night baselines, the 7-day BP window and the 3-day steps run.
WINDOW_DAYS = BASELINE_NIGHTS + 3

WEARABLE_CONSENT = "wearable_data"


async def _data_quality_notes(
    db: AsyncSession, member: Member, snap: BandSnapshot, as_of: date, start: date, cutoff
) -> list[str]:
    notes: list[str] = []
    resent = [r for r in snap.readings() if r.versions > 1]
    if resent:
        notes.append(
            f"{len(resent)} reading(s) in the last {WINDOW_DAYS + 1} days were sent more than once; "
            f"the most recent version is used."
        )
    late = await band.count_late_rows(db, member.id, start, as_of, cutoff)
    if late:
        notes.append(
            f"{late} reading(s) arrived after {fmt_date(as_of)} and are ignored for this date."
        )
    if snap.any_on(LAST_NIGHT_CODES, as_of):
        missing = [
            c
            for c in ("heart_rate_variability", "resting_heart_rate", "sleep_total_minutes")
            if snap.get(c, as_of) is None
        ]
        if missing:
            names = ", ".join(c.replace("_", " ") for c in missing)
            notes.append(f"Missing for last night: {names}. Not estimated.")
    return notes


async def build_today(
    db: AsyncSession, member: Member, as_of: date, persist: bool = True
) -> TodayOut:
    """Apply the Today rules. With persist=False (used by chat to read today's
    action) no escalation, audit entry or commit is made."""
    cutoff = band.as_of_cutoff(as_of, member.timezone)
    start = as_of - timedelta(days=WINDOW_DAYS)
    notes: list[str] = []

    if await clinical.has_consent(db, member.id, WEARABLE_CONSENT):
        readings = await band.latest_readings(db, member.id, start, as_of, cutoff)
    else:
        readings = []
        notes.append("Band data isn't used: there is no wearable-data consent on record.")
    snap = BandSnapshot(readings)

    protocol = await clinical.get_active_protocol(db, member.id)
    if protocol is None:
        notes.append("No signed protocol on record, so there is no planned session to show.")
    plan = PlanTargets.from_protocol_body(protocol.body if protocol else None, as_of)

    decision: TodayDecision = evaluate(as_of, snap, plan)
    notes = (
        notes + decision.notes + await _data_quality_notes(db, member, snap, as_of, start, cutoff)
    )

    physician_name = member.physician.display_name
    escalation_rows: list[Escalation] = []
    for flag in decision.red_flags if persist else []:
        existing = await escalations.find_escalation(
            db,
            member_id=member.id,
            source=EscalationSource.today_rule,
            category=flag.category,
            as_of_date=as_of,
        )
        if existing is None:
            existing = await escalations.create_escalation(
                db,
                member_id=member.id,
                physician_id=member.physician_id,
                source=EscalationSource.today_rule,
                category=flag.category,
                urgency=flag.urgency,
                as_of_date=as_of,
                reason=flag.reason,
                evidence=[
                    {
                        "label": e.label,
                        "value": e.value,
                        "date": e.day.isoformat() if e.day else None,
                        "source_ids": list(e.source_ids),
                    }
                    for e in flag.evidence
                ],
            )
            audit.log(
                db,
                actor="system:today",
                member_id=member.id,
                action="escalate",
                detail={"escalation_id": str(existing.id), "flag": flag.code},
            )
        if existing not in escalation_rows:
            escalation_rows.append(existing)

    if persist:
        audit.log(
            db,
            actor=f"member:{member.id}",
            member_id=member.id,
            action="view_today",
            detail={
                "as_of": as_of.isoformat(),
                "band_window": [start.isoformat(), as_of.isoformat()],
                "readings": len(readings),
                "rule": decision.rule,
            },
        )
        await db.commit()
    else:
        escalation_rows = [
            e
            for e in await escalations.list_escalations(db, member.id)
            if e.source == EscalationSource.today_rule and e.as_of_date == as_of
        ]

    last_sync = max((r.ingested_at for r in readings), default=None)
    return TodayOut(
        member_id=member.id,
        as_of=as_of,
        rule=decision.rule,
        rule_name=decision.rule_name,
        kind=decision.kind,
        headline=decision.headline,
        detail=decision.detail,
        planned_session=decision.planned_session,
        evidence=[
            EvidenceOut(label=e.label, value=e.value, date=e.day, source_ids=list(e.source_ids))
            for e in decision.evidence
        ],
        notes=notes,
        red_flags=[
            RedFlagOut(code=f.code, urgency=f.urgency, reason=f.reason) for f in decision.red_flags
        ],
        escalations=[escalation_out(e, physician_name) for e in escalation_rows],
        last_sync_at=last_sync,
        physician_name=physician_name,
    )
