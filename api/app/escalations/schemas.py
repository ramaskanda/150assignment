import uuid
from datetime import date, datetime
from typing import Any

from app.core.schemas import ORMModel
from app.escalations.models import Escalation


class EscalationOut(ORMModel):
    id: uuid.UUID
    source: str
    category: str
    urgency: str
    as_of_date: date
    reason: str
    status: str
    query_id: uuid.UUID | None = None
    evidence: list[dict[str, Any]] | None = None
    physician_name: str | None = None
    created_at: datetime


def escalation_out(e: Escalation, physician_name: str | None) -> EscalationOut:
    out = EscalationOut.model_validate(e)
    out.physician_name = physician_name
    return out
