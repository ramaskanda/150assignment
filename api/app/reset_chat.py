"""Deletes every chat conversation, for a clean demo: sessions, questions,
replies, the escalations the chat raised and the chat's audit rows.

Today-screen escalations, members and all health data are kept.

    python -m app.reset_chat            # count only
    python -m app.reset_chat --yes      # delete
"""

import sys

import psycopg

from app.core.config import get_settings

CHAT_AUDIT = (
    "actor = 'system:chat' OR action LIKE '%chat%' "
    "OR action IN ('refuse_other_person', 'build_context', 'band_history_lookup')"
)


def counts(conn: psycopg.Connection) -> str:
    one = lambda sql: conn.execute(sql).fetchone()[0]  # noqa: E731
    return (
        f"sessions={one('SELECT count(*) FROM chat_sessions')} "
        f"queries={one('SELECT count(*) FROM chat_queries')} "
        f"responses={one('SELECT count(*) FROM chat_responses')} "
        f"chat_escalations={one("SELECT count(*) FROM escalations WHERE source LIKE 'chat%'")} "
        f"chat_audit={one(f'SELECT count(*) FROM audit_log WHERE {CHAT_AUDIT}')}"
    )


def main() -> int:
    url = get_settings().database_url.replace("postgresql+psycopg://", "postgresql://")
    with psycopg.connect(url) as conn:
        print("before:", counts(conn))
        if "--yes" not in sys.argv:
            print("count only; pass --yes to delete")
            return 0
        # Order follows the foreign keys: replies point at escalations,
        # escalations point at questions, questions at sessions.
        conn.execute("DELETE FROM chat_responses")
        conn.execute("DELETE FROM escalations WHERE source LIKE 'chat%'")
        conn.execute("DELETE FROM chat_queries")
        conn.execute("DELETE FROM chat_sessions")
        conn.execute(f"DELETE FROM audit_log WHERE {CHAT_AUDIT}")
        conn.commit()
        print("after: ", counts(conn))
    return 0


if __name__ == "__main__":
    sys.exit(main())
