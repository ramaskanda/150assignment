"""The shared API key on /api/v1 (X-API-Key)."""

import pytest
from pydantic import SecretStr, ValidationError

from app.core.config import Settings, get_settings
from tests.conftest import as_member

KEY = "k" * 48


@pytest.fixture
def keyed_client(client):
    settings = get_settings().model_copy(update={"api_key": SecretStr(KEY)})
    client.app.dependency_overrides[get_settings] = lambda: settings
    return client


def test_unit_tests_run_without_a_key(client):
    assert client.get("/api/v1/members").status_code == 200


def test_missing_or_wrong_key_is_rejected(keyed_client):
    assert keyed_client.get("/api/v1/members").status_code == 401
    wrong = {"X-API-Key": "x" * 48}
    assert keyed_client.get("/api/v1/members", headers=wrong).status_code == 401
    # Checked before the member header, so nothing about members leaks.
    r = keyed_client.get("/api/v1/me/today", headers=as_member("MBR-001"))
    assert r.status_code == 401
    assert r.json()["detail"] == "Missing or invalid API key"


def test_right_key_is_accepted(keyed_client):
    headers = {"X-API-Key": KEY, **as_member("MBR-001")}
    assert keyed_client.get("/api/v1/me/today", headers=headers).status_code == 200


def test_health_stays_open_for_the_platform_check(keyed_client):
    assert keyed_client.get("/health").status_code == 200


def test_cors_preflight_allows_the_key_header(keyed_client):
    r = keyed_client.options(
        "/api/v1/members",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": "x-api-key,x-member-id",
        },
    )
    assert r.status_code == 200
    assert "x-api-key" in r.headers["access-control-allow-headers"].lower()


def test_short_key_is_refused_at_startup():
    with pytest.raises(ValidationError, match="at least 32"):
        Settings(api_key="too-short")
    assert Settings(api_key="").api_key is None


def test_api_refuses_to_start_without_a_key_outside_tests():
    with pytest.raises(ValidationError, match="API_KEY is required"):
        Settings(environment="local", api_key="")
    assert Settings(environment="local", api_key=KEY).api_key is not None
