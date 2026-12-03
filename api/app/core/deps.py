from dataclasses import dataclass
from datetime import date
from typing import Annotated

from fastapi import Depends, Header, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.core.database import get_session, scope_to_member
from app.members import crud as members_crud
from app.members.models import Member

DbSession = Annotated[AsyncSession, Depends(get_session)]

AppSettings = Annotated[Settings, Depends(get_settings)]


@dataclass
class MemberScope:
    db: AsyncSession
    member: Member


async def get_member_scope(
    db: DbSession,
    x_member_id: Annotated[str | None, Header(alias="X-Member-Id")] = None,
) -> MemberScope:
    """Demo stand-in for authentication: the member switcher sends X-Member-Id.

    In production the member id comes from a verified token. Either way, the
    database session is scoped to that member before any query runs, so RLS
    applies to everything the request reads or writes.
    """
    if not x_member_id:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "X-Member-Id header required")
    scope_to_member(db, x_member_id)
    member = await members_crud.get_member(db, x_member_id)
    if member is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Unknown or inactive member")
    return MemberScope(db=db, member=member)


CurrentMember = Annotated[MemberScope, Depends(get_member_scope)]


def get_as_of(
    settings: AppSettings,
    as_of: Annotated[date | None, Query(description="Defaults to 27 Nov 2026")] = None,
) -> date:
    return as_of or settings.default_as_of


AsOf = Annotated[date, Depends(get_as_of)]
