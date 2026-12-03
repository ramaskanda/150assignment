import uuid
from datetime import date
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.escalations.models import Escalation


async def create_escalation(
    db: AsyncSession,
    *,
    member_id: str,
    physician_id: str,
    source: str,
    category: str,
    urgency: str,
    as_of_date: date,
    reason: str,
    evidence: list[dict[str, Any]] | None = None,
    query_id: uuid.UUID | None = None,
) -> Escalation:
    escalation = Escalation(
        member_id=member_id,
        physician_id=physician_id,
        source=source,
        category=category,
        urgency=urgency,
        as_of_date=as_of_date,
        reason=reason,
        evidence=evidence,
        query_id=query_id,
    )
    db.add(escalation)
    await db.flush()
    return escalation


async def find_escalation(
    db: AsyncSession, *, member_id: str, source: str, category: str, as_of_date: date
) -> Escalation | None:
    """Used to avoid re-sending the same Today-screen red flag every page view."""
    stmt = (
        select(Escalation)
        .where(
            Escalation.member_id == member_id,
            Escalation.source == source,
            Escalation.category == category,
            Escalation.as_of_date == as_of_date,
            Escalation.is_active,
        )
        .order_by(Escalation.created_at)
        .limit(1)
    )
    return (await db.scalars(stmt)).one_or_none()


async def list_escalations(db: AsyncSession, member_id: str) -> list[Escalation]:
    stmt = (
        select(Escalation)
        .where(Escalation.member_id == member_id, Escalation.is_active)
        .order_by(Escalation.created_at.desc())
    )
    return list(await db.scalars(stmt))
