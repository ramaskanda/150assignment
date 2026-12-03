import datetime as dt
from typing import Any

from app.core.schemas import ORMModel


class BiomarkerOut(ORMModel):
    id: str
    biomarker_name: str
    category: str | None
    value: float | None
    value_text: str | None
    unit: str
    measured_at: dt.date
    ref_low: float | None
    ref_high: float | None
    opt_low: float | None
    opt_high: float | None
    status: str
    interpretation: str
    document_id: str | None


class ProtocolOut(ORMModel):
    id: str
    status: str
    issued_at: dt.date
    next_review: dt.date | None
    synopsis: str | None
    signed_by: str
    body: dict[str, Any]


class YouAgeOut(ORMModel):
    calculated_at: dt.date | None
    chronological_age: float | None
    youage: float | None
    status: str
    pending_reason: str | None
    organs: list[dict[str, Any]]


class IntakeOut(ORMModel):
    answers: dict[str, Any]
    updated_at: dt.datetime
