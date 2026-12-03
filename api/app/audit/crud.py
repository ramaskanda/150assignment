from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.audit.models import AuditLog


def log(
    db: AsyncSession,
    *,
    actor: str,
    member_id: str | None,
    action: str,
    detail: dict[str, Any] | None = None,
) -> None:
    """Record an access or action. ``detail`` must describe what was read
    (tables, date ranges, counts), never the health values themselves."""
    db.add(AuditLog(actor=actor, member_id=member_id, action=action, detail=detail))
