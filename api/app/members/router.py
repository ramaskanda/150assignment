from fastapi import APIRouter

from app.core.deps import CurrentMember, DbSession
from app.members import crud
from app.members.schemas import MemberProfile, MemberSummary, PhysicianOut

router = APIRouter(tags=["members"])


@router.get("/members", response_model=list[MemberSummary])
async def list_members(db: DbSession) -> list[MemberSummary]:
    """Member switcher (demo only; replaced by login in production)."""
    return [
        MemberSummary(id=m.id, first_name=m.identity.first_name, last_name=m.identity.last_name)
        for m in await crud.list_members(db)
    ]


@router.get("/me", response_model=MemberProfile)
async def me(scope: CurrentMember) -> MemberProfile:
    m = scope.member
    return MemberProfile(
        id=m.id,
        first_name=m.identity.first_name,
        last_name=m.identity.last_name,
        city=m.identity.city,
        gender=m.gender,
        age_years=m.age_years,
        program_start=m.program_start,
        physician=PhysicianOut.model_validate(m.physician),
    )
