from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.members.models import Member, MemberIdentity


async def list_members(db: AsyncSession) -> list[Member]:
    stmt = select(Member).where(Member.is_active).order_by(Member.id)
    return list((await db.scalars(stmt)).unique())


async def get_member(db: AsyncSession, member_id: str) -> Member | None:
    stmt = select(Member).where(Member.id == member_id, Member.is_active)
    return (await db.scalars(stmt)).unique().one_or_none()


async def other_member_identifiers(db: AsyncSession, member_id: str) -> list[tuple[str, str, str]]:
    """(member_id, first_name, last_name) for every other member.

    Used only by the chat code check that refuses questions about other people.
    The result never leaves the server and is never sent to the model.
    """
    stmt = (
        select(MemberIdentity.member_id, MemberIdentity.first_name, MemberIdentity.last_name)
        .where(MemberIdentity.member_id != member_id, MemberIdentity.is_active)
        .order_by(MemberIdentity.member_id)
    )
    return [tuple(r) for r in (await db.execute(stmt)).all()]
