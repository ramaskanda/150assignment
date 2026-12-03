from fastapi import APIRouter

from app.core.deps import AsOf, CurrentMember
from app.today.schemas import TodayOut
from app.today.service import build_today

router = APIRouter(prefix="/me", tags=["today"])


@router.get("/today", response_model=TodayOut)
async def today(scope: CurrentMember, as_of: AsOf) -> TodayOut:
    """Today's single action, decided by the ordered rules (no AI)."""
    return await build_today(scope.db, scope.member, as_of)
