"""App role, grants, row-level security and updated_at triggers

Revision ID: 0002
Revises: 0001
"""

from collections.abc import Sequence

from alembic import op

from app.core.config import get_settings

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

ALL_TABLES = [
    "physicians",
    "members",
    "member_identity",
    "consents",
    "metric_definitions",
    "band_metric_raw",
    "lab_documents",
    "biomarker_results",
    "youage_scores",
    "protocols",
    "intake_answers",
    "chat_sessions",
    "chat_queries",
    "chat_responses",
    "escalations",
    "audit_log",
]

# Rows belong to exactly one member -> RLS on member_id.
MEMBER_SCOPED = [
    "consents",
    "band_metric_raw",
    "lab_documents",
    "biomarker_results",
    "youage_scores",
    "protocols",
    "intake_answers",
    "chat_sessions",
    "chat_queries",
    "chat_responses",
    "escalations",
    "audit_log",
]

# Tables the API writes to while acting for a member.
APP_WRITABLE = ["chat_sessions", "chat_queries", "chat_responses", "escalations", "audit_log"]


def upgrade() -> None:
    role = get_settings().app_db_role

    op.execute(
        f"""
        DO $$
        BEGIN
            IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = '{role}') THEN
                CREATE ROLE "{role}" NOLOGIN;
            END IF;
        END
        $$;
        """
    )
    # Let the connecting (owner) user switch into the restricted role per request.
    op.execute(f'GRANT "{role}" TO CURRENT_USER')
    op.execute(f'GRANT USAGE ON SCHEMA public TO "{role}"')

    for table in ALL_TABLES:
        op.execute(f'GRANT SELECT ON {table} TO "{role}"')
    for table in APP_WRITABLE:
        op.execute(f'GRANT INSERT, UPDATE ON {table} TO "{role}"')
    op.execute(f'GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO "{role}"')

    for table in MEMBER_SCOPED:
        op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
        op.execute(
            f"""
            CREATE POLICY member_isolation ON {table}
                FOR ALL TO "{role}"
                USING (member_id = current_setting('app.member_id', true))
                WITH CHECK (member_id = current_setting('app.member_id', true))
            """
        )

    op.execute(
        """
        CREATE OR REPLACE FUNCTION set_updated_at() RETURNS trigger AS $$
        BEGIN
            NEW.updated_at = now();
            RETURN NEW;
        END;
        $$ LANGUAGE plpgsql;
        """
    )
    for table in ALL_TABLES:
        op.execute(
            f"CREATE TRIGGER trg_{table}_updated_at BEFORE UPDATE ON {table} "
            f"FOR EACH ROW EXECUTE FUNCTION set_updated_at()"
        )


def downgrade() -> None:
    role = get_settings().app_db_role
    for table in ALL_TABLES:
        op.execute(f"DROP TRIGGER IF EXISTS trg_{table}_updated_at ON {table}")
    op.execute("DROP FUNCTION IF EXISTS set_updated_at()")
    for table in MEMBER_SCOPED:
        op.execute(f"DROP POLICY IF EXISTS member_isolation ON {table}")
        op.execute(f"ALTER TABLE {table} DISABLE ROW LEVEL SECURITY")
    op.execute(f'REVOKE ALL ON ALL TABLES IN SCHEMA public FROM "{role}"')
    op.execute(f'REVOKE ALL ON ALL SEQUENCES IN SCHEMA public FROM "{role}"')
    op.execute(f'REVOKE USAGE ON SCHEMA public FROM "{role}"')
