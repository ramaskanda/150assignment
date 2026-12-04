"""Row-level security on member_identity

The chat no longer reads other members' names (it used to, to refuse
questions that named them). Names are now visible to the app role only for
the member the request is scoped to. The member switcher still lists names:
it runs unscoped, as the owning role, which RLS does not restrict.

Revision ID: 0004
Revises: 0003
"""

from collections.abc import Sequence

from alembic import op

from app.core.config import get_settings

revision: str = "0004"
down_revision: str | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    role = get_settings().app_db_role
    op.execute("ALTER TABLE member_identity ENABLE ROW LEVEL SECURITY")
    op.execute(
        f"""
        CREATE POLICY member_isolation ON member_identity
            FOR ALL TO "{role}"
            USING (member_id = current_setting('app.member_id', true))
            WITH CHECK (member_id = current_setting('app.member_id', true))
        """
    )


def downgrade() -> None:
    op.execute("DROP POLICY IF EXISTS member_isolation ON member_identity")
    op.execute("ALTER TABLE member_identity DISABLE ROW LEVEL SECURITY")
