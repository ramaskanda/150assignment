import hmac
from dataclasses import dataclass
from datetime import date
from typing import Annotated

from fastapi import Depends, Header, HTTPException, Query, Security, status
from fastapi.security import APIKeyHeader
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.core.database import get_session, scope_to_member
from app.members import crud as members_crud
from app.members.models import Member

DbSession = Annotated[AsyncSession, Depends(get_session)]

AppSettings = Annotated[Settings, Depends(get_settings)]

API_KEY_HEADER = "X-API-Key"
# Declared as a security scheme so /docs shows an "Authorize" box for it.
_api_key_header = APIKeyHeader(name=API_KEY_HEADER, auto_error=False)


def require_api_key(
    settings: AppSettings,
    key: Annotated[str | None, Security(_api_key_header)] = None,
) -> None:
    """Reject requests without the shared API key (when one is configured).

    Runs before any other dependency on /api/v1, so an unauthenticated request
    never opens a database session.
    """
    expected = settings.api_key
    if expected is None:
        return
    # Constant-time comparison, so response timing doesn't leak the key.
    if not key or not hmac.compare_digest(key.encode(), expected.get_secret_value().encode()):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing or invalid API key")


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
