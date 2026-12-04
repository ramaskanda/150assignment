from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.members.models import Member


async def list_members(db: AsyncSession) -> list[Member]:
    stmt = select(Member).where(Member.is_active).order_by(Member.id)
    return list((await db.scalars(stmt)).unique())


async def get_member(db: AsyncSession, member_id: str) -> Member | None:
    stmt = select(Member).where(Member.id == member_id, Member.is_active)
    return (await db.scalars(stmt)).unique().one_or_none()
