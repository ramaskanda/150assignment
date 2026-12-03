from datetime import date

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.clinical.models import (
    BiomarkerResult,
    IntakeAnswers,
    LabDocument,
    Protocol,
    ProtocolStatus,
    YouAgeScore,
)
from app.members.models import Consent


def get_active_protocol(db: Session, member_id: str) -> Protocol | None:
    stmt = select(Protocol).where(
        Protocol.member_id == member_id,
        Protocol.status == ProtocolStatus.signed,
        Protocol.is_active,
    )
    return db.scalars(stmt).one_or_none()


def list_biomarkers(
    db: Session, member_id: str, measured_on_or_before: date | None = None
) -> list[BiomarkerResult]:
    stmt = select(BiomarkerResult).where(
        BiomarkerResult.member_id == member_id, BiomarkerResult.is_active
    )
    if measured_on_or_before:
        stmt = stmt.where(BiomarkerResult.measured_at <= measured_on_or_before)
    stmt = stmt.order_by(BiomarkerResult.biomarker_name, BiomarkerResult.measured_at.desc())
    return list(db.scalars(stmt))


def list_lab_documents(db: Session, member_id: str) -> list[LabDocument]:
    stmt = (
        select(LabDocument)
        .where(LabDocument.member_id == member_id, LabDocument.is_active)
        .order_by(LabDocument.uploaded_at)
    )
    return list(db.scalars(stmt))


def latest_youage(db: Session, member_id: str) -> YouAgeScore | None:
    stmt = (
        select(YouAgeScore)
        .where(YouAgeScore.member_id == member_id, YouAgeScore.is_active)
        .order_by(YouAgeScore.calculated_at.desc().nulls_last())
        .limit(1)
    )
    return db.scalars(stmt).one_or_none()


def get_intake(db: Session, member_id: str) -> IntakeAnswers | None:
    stmt = select(IntakeAnswers).where(
        IntakeAnswers.member_id == member_id, IntakeAnswers.is_active
    )
    return db.scalars(stmt).one_or_none()


def has_consent(db: Session, member_id: str, consent_type: str) -> bool:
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
    return bool(db.scalar(stmt))
