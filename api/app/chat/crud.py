import uuid
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from app.chat.models import ChatQuery, ChatResponse, ChatSession, ResponseAuthor

TITLE_MAX = 60


def create_session(db: Session, member_id: str) -> ChatSession:
    session = ChatSession(member_id=member_id, title="New conversation", turn_count=0)
    db.add(session)
    db.flush()
    return session


def list_sessions(db: Session, member_id: str) -> list[ChatSession]:
    stmt = (
        select(ChatSession)
        .where(ChatSession.member_id == member_id, ChatSession.is_active)
        .order_by(ChatSession.last_activity_at.desc())
    )
    return list(db.scalars(stmt))


def get_session(
    db: Session, member_id: str, session_id: uuid.UUID, for_update: bool = False
) -> ChatSession | None:
    stmt = select(ChatSession).where(
        ChatSession.id == session_id,
        ChatSession.member_id == member_id,
        ChatSession.is_active,
    )
    if for_update:
        stmt = stmt.with_for_update()
    return db.scalars(stmt).one_or_none()


def soft_delete_session(db: Session, session: ChatSession) -> None:
    session.is_active = False
    db.flush()


def get_query(db: Session, member_id: str, query_id: uuid.UUID) -> ChatQuery | None:
    stmt = (
        select(ChatQuery)
        .options(selectinload(ChatQuery.responses))
        .where(ChatQuery.id == query_id, ChatQuery.member_id == member_id, ChatQuery.is_active)
    )
    return db.scalars(stmt).one_or_none()


def get_query_by_client_id(
    db: Session, member_id: str, client_query_id: uuid.UUID
) -> ChatQuery | None:
    stmt = (
        select(ChatQuery)
        .options(selectinload(ChatQuery.responses))
        .where(
            ChatQuery.member_id == member_id,
            ChatQuery.client_query_id == client_query_id,
            ChatQuery.is_active,
        )
    )
    return db.scalars(stmt).one_or_none()


def create_query(
    db: Session, session: ChatSession, client_query_id: uuid.UUID, text: str, as_of: date
) -> ChatQuery:
    """Insert the member's question. The caller holds a row lock on the session
    (get_session(for_update=True)) so seq numbers cannot collide."""
    seq = (
        db.scalar(
            select(func.coalesce(func.max(ChatQuery.seq), 0)).where(
                ChatQuery.session_id == session.id
            )
        )
        or 0
    ) + 1
    query = ChatQuery(
        session_id=session.id,
        member_id=session.member_id,
        client_query_id=client_query_id,
        seq=seq,
        text=text,
        as_of_date=as_of,
    )
    db.add(query)
    if session.turn_count == 0:
        title = " ".join(text.split())
        session.title = title if len(title) <= TITLE_MAX else title[: TITLE_MAX - 1] + "…"
    session.turn_count = seq
    session.last_activity_at = datetime.now(UTC)
    db.flush()
    return query


def add_response(db: Session, query: ChatQuery, **fields: Any) -> ChatResponse:
    response = ChatResponse(member_id=query.member_id, **fields)
    query.responses.append(response)  # sets query_id and keeps the loaded list current
    db.flush()
    return response


@dataclass
class Turn:
    query: ChatQuery
    response: ChatResponse  # latest delivered reply from the assistant or system
    physician_replies: list[ChatResponse] = field(default_factory=list)


def latest_delivered(query: ChatQuery) -> ChatResponse | None:
    replies = [
        r
        for r in query.responses
        if r.is_active and r.delivered and r.author != ResponseAuthor.physician
    ]
    return replies[-1] if replies else None


def delivered_turns(db: Session, session: ChatSession) -> list[Turn]:
    """The conversation as the member sees it.

    A query appears only once it has a delivered reply. Queries that only ever
    got errors or timeouts (for example a send the member abandoned and
    re-typed) stay in the database for audit but are not shown, and are never
    sent to the model as history.
    """
    stmt = (
        select(ChatQuery)
        .options(selectinload(ChatQuery.responses))
        .where(ChatQuery.session_id == session.id, ChatQuery.is_active)
        .order_by(ChatQuery.seq)
    )
    turns: list[Turn] = []
    for query in db.scalars(stmt):
        reply = latest_delivered(query)
        if reply is None:
            continue
        physician = [
            r for r in query.responses if r.is_active and r.author == ResponseAuthor.physician
        ]
        turns.append(Turn(query=query, response=reply, physician_replies=physician))
    return turns
