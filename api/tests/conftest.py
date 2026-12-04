"""Test setup: a dedicated Postgres database, migrated and seeded once per run.

Set TEST_DATABASE_URL to override (default: local concierge_test). The
schema is dropped and recreated, so never point this at real data.
"""

import os

TEST_DB = os.environ.get("TEST_DATABASE_URL", "postgresql+psycopg://localhost:5432/concierge_test")
# Must be set before app modules import settings.
os.environ["DATABASE_URL"] = TEST_DB
os.environ["DB_NULL_POOL"] = "true"  # each TestClient / asyncio.run has its own event loop
# Unit tests run without a key (tests/test_api_key.py covers the check) and
# never pick up a real one from the shell.
os.environ["ENVIRONMENT"] = "test"
os.environ.pop("API_KEY", None)
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import asyncio  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

if sys.platform == "win32":
    # psycopg's async mode can't run on Windows' default ProactorEventLoop.
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import pytest  # noqa: E402
from alembic import command  # noqa: E402
from alembic.config import Config  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import create_engine, text  # noqa: E402

API_DIR = Path(__file__).resolve().parents[1]
SEED_DIR = API_DIR / "seed_data"


@pytest.fixture(scope="session", autouse=True)
def database():
    engine = create_engine(TEST_DB)
    with engine.begin() as conn:
        conn.execute(text("DROP SCHEMA public CASCADE"))
        conn.execute(text("CREATE SCHEMA public"))
    engine.dispose()

    cfg = Config(str(API_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(API_DIR / "alembic"))
    cfg.set_main_option("sqlalchemy.url", TEST_DB)
    command.upgrade(cfg, "head")

    from app.core.database import SessionLocal
    from app.seed import load

    async def seed():
        async with SessionLocal() as session:
            return await load(SEED_DIR, session)

    yield asyncio.run(seed())


@pytest.fixture(scope="session")
def load_report(database):
    return database


@pytest.fixture
def client():
    from app.main import app

    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


def as_member(member_id: str) -> dict[str, str]:
    return {"X-Member-Id": member_id}
