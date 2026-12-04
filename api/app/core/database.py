"""Async engine, session factory and member scoping for row-level security.

A request that acts for a member stores the member id in ``session.info``.
At the start of every transaction (including the new one that begins after
a commit) we switch to the restricted app role and set ``app.member_id``.
RLS policies on member-scoped tables compare against that setting, so a
query that forgets its ``WHERE member_id = ...`` returns nothing rather
than another member's rows.
"""

import asyncio
import logging
from collections.abc import AsyncIterator
from datetime import datetime
from enum import StrEnum
from typing import Any

import psycopg
from sqlalchemy import Boolean, DateTime, MetaData, event, func, text, true
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column
from sqlalchemy.pool import NullPool

from app.core.config import get_settings

NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)
    type_annotation_map = {dict[str, Any]: JSONB, list[Any]: JSONB}


class TimestampedModel(Base):
    """Common columns on every table.

    ``updated_at`` is also maintained by a database trigger (see the initial
    migration) so changes made outside the ORM keep it accurate.
    ``is_active`` is the soft-delete flag; CRUD reads filter on it.
    """

    __abstract__ = True
    # Load server-generated values (created_at, updated_at) right after INSERT/UPDATE.
    __mapper_args__ = {"eager_defaults": True}

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean, server_default=true(), default=True, nullable=False
    )


def check_in(column: str, enum: type[StrEnum]) -> str:
    values = ", ".join(f"'{e.value}'" for e in enum)
    return f"{column} IN ({values})"


settings = get_settings()
logger = logging.getLogger("app.db")

# A new connection can be dropped while the database wakes or restarts
# ("server closed the connection unexpectedly"). Retry it a few times before
# the request fails, so the first visitor after a quiet spell gets a page.
CONNECT_ATTEMPTS = 4
CONNECT_BACKOFF_SECONDS = 0.5
_conninfo = (
    make_url(settings.database_url)
    .set(drivername="postgresql")
    .render_as_string(hide_password=False)
)


async def _connect() -> psycopg.AsyncConnection:
    for attempt in range(1, CONNECT_ATTEMPTS + 1):
        try:
            return await psycopg.AsyncConnection.connect(_conninfo)
        except psycopg.OperationalError:
            if attempt == CONNECT_ATTEMPTS:
                raise
            logger.warning("database connect failed, retrying (attempt %s)", attempt)
            await asyncio.sleep(CONNECT_BACKOFF_SECONDS * attempt)
    raise AssertionError("unreachable")


# psycopg 3 serves both sync (Alembic) and async (the app) from the same URL.
engine = create_async_engine(
    settings.database_url,
    async_creator=_connect,
    pool_pre_ping=True,
    **({"poolclass": NullPool} if settings.db_null_pool else {}),
)

SessionLocal = async_sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

MEMBER_SCOPE_KEY = "member_id"


# AsyncSession wraps a sync Session, so this sync event still fires at the start
# of every transaction (SQLAlchemy runs it inside the async connection).
@event.listens_for(Session, "after_begin")
def _apply_member_scope(session: Session, transaction, connection) -> None:
    member_id = session.info.get(MEMBER_SCOPE_KEY)
    if not member_id:
        return
    connection.exec_driver_sql(f'SET LOCAL ROLE "{settings.app_db_role}"')
    connection.execute(
        text("SELECT set_config('app.member_id', :member_id, true)"),
        {"member_id": member_id},
    )


def scope_to_member(session: AsyncSession, member_id: str) -> None:
    """Scope a session to one member. Must be called before the first query."""
    if session.in_transaction():
        raise RuntimeError("scope_to_member must be called before the session begins")
    session.info[MEMBER_SCOPE_KEY] = member_id


async def get_session() -> AsyncIterator[AsyncSession]:
    async with SessionLocal() as session:
        yield session
