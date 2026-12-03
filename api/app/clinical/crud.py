from datetime import date

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.clinical.models import (
    BiomarkerResult,
    IntakeAnswers,
    LabDocument,
    Protocol,
    ProtocolStatus,
    YouAgeScore,
)
from app.members.models import Consent


async def get_active_protocol(db: AsyncSession, member_id: str) -> Protocol | None:
    stmt = select(Protocol).where(
        Protocol.member_id == member_id,
        Protocol.status == ProtocolStatus.signed,
        Protocol.is_active,
    )
    return (await db.scalars(stmt)).one_or_none()


async def list_biomarkers(
    db: AsyncSession, member_id: str, measured_on_or_before: date | None = None
) -> list[BiomarkerResult]:
    stmt = select(BiomarkerResult).where(
        BiomarkerResult.member_id == member_id, BiomarkerResult.is_active
    )
    if measured_on_or_before:
        stmt = stmt.where(BiomarkerResult.measured_at <= measured_on_or_before)
    stmt = stmt.order_by(BiomarkerResult.biomarker_name, BiomarkerResult.measured_at.desc())
    return list(await db.scalars(stmt))


async def list_lab_documents(db: AsyncSession, member_id: str) -> list[LabDocument]:
    stmt = (
        select(LabDocument)
        .where(LabDocument.member_id == member_id, LabDocument.is_active)
        .order_by(LabDocument.uploaded_at)
    )
    return list(await db.scalars(stmt))


async def latest_youage(db: AsyncSession, member_id: str) -> YouAgeScore | None:
    stmt = (
        select(YouAgeScore)
        .where(YouAgeScore.member_id == member_id, YouAgeScore.is_active)
        .order_by(YouAgeScore.calculated_at.desc().nulls_last())
        .limit(1)
    )
    return (await db.scalars(stmt)).one_or_none()


async def get_intake(db: AsyncSession, member_id: str) -> IntakeAnswers | None:
    stmt = select(IntakeAnswers).where(
        IntakeAnswers.member_id == member_id, IntakeAnswers.is_active
    )
    return (await db.scalars(stmt)).one_or_none()


async def has_consent(db: AsyncSession, member_id: str, consent_type: str) -> bool:
    """Latest consent record of this type decides. No record means no consent."""
    stmt = (
        select(Consent.granted)
        .where(
            Consent.member_id == member_id,
            Consent.consent_type == consent_type,
            Consent.is_active,
        )
        .order_by(Consent.recorded_at.desc())
        .limit(1)
    )
    return bool(await db.scalar(stmt))
