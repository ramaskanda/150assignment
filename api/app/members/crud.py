from sqlalchemy import select
from sqlalchemy.orm import Session

from app.members.models import Member, MemberIdentity


def list_members(db: Session) -> list[Member]:
    stmt = select(Member).where(Member.is_active).order_by(Member.id)
    return list(db.scalars(stmt).unique())


def get_member(db: Session, member_id: str) -> Member | None:
    stmt = select(Member).where(Member.id == member_id, Member.is_active)
    return db.scalars(stmt).unique().one_or_none()


def other_member_identifiers(db: Session, member_id: str) -> list[tuple[str, str, str]]:
    """(member_id, first_name, last_name) for every other member.

    Used only by the chat code check that refuses questions about other people.
    The result never leaves the server and is never sent to the model.
    """
    stmt = (
        select(MemberIdentity.member_id, MemberIdentity.first_name, MemberIdentity.last_name)
        .where(MemberIdentity.member_id != member_id, MemberIdentity.is_active)
        .order_by(MemberIdentity.member_id)
    )
    return [tuple(r) for r in db.execute(stmt).all()]
