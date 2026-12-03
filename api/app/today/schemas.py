from datetime import date, datetime

from pydantic import BaseModel

from app.core.schemas import EvidenceOut
from app.escalations.schemas import EscalationOut


class RedFlagOut(BaseModel):
    code: str
    urgency: str
    reason: str


class TodayOut(BaseModel):
    member_id: str
    as_of: date
    rule: int
    rule_name: str
    kind: str
    headline: str
    detail: str
    planned_session: str | None
    evidence: list[EvidenceOut]
    notes: list[str]
    red_flags: list[RedFlagOut]
    escalations: list[EscalationOut]
    last_sync_at: datetime | None
    physician_name: str
