from fastapi import APIRouter

from app.core.deps import CurrentMember
from app.escalations import crud
from app.escalations.schemas import EscalationOut, escalation_out

router = APIRouter(prefix="/me", tags=["escalations"])


@router.get("/escalations", response_model=list[EscalationOut])
async def list_escalations(scope: CurrentMember) -> list[EscalationOut]:
    name = scope.member.physician.display_name
    return [escalation_out(e, name) for e in await crud.list_escalations(scope.db, scope.member.id)]
