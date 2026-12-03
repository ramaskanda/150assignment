import pytest

from tests.conftest import as_member

EXPECTED = {
    "MBR-001": (3, "recovery_day"),  # slept 5 h 12 min
    "MBR-002": (2, "missing_data"),  # no Band data on 27 Nov
    "MBR-003": (1, "red_flag"),  # BP >= 140/90 on 7 of 7 days
    "MBR-004": (4, "light_activity"),  # HRV 25% below 7-day average
    "MBR-005": (6, "walk"),  # steps < 5,000 for 24-26 Nov
}


@pytest.mark.parametrize("member_id", EXPECTED)
def test_today_rule_per_member(client, member_id):
    res = client.get("/api/v1/me/today", headers=as_member(member_id))
    assert res.status_code == 200
    body = res.json()
    assert (body["rule"], body["kind"]) == EXPECTED[member_id]
    assert body["as_of"] == "2026-11-27"


def test_red_flag_shows_reason_and_escalates_once(client):
    headers = as_member("MBR-003")
    first = client.get("/api/v1/me/today", headers=headers).json()
    second = client.get("/api/v1/me/today", headers=headers).json()
    assert first["headline"] == "Please speak to your physician"
    assert "7 of 7 days" in first["detail"]
    assert first["planned_session"] is None
    assert len(first["escalations"]) == 1
    assert first["escalations"][0]["id"] == second["escalations"][0]["id"]
    assert first["escalations"][0]["physician_name"] == "Dr. Asha Menon"


def test_evidence_has_dates_and_source_ids(client):
    body = client.get("/api/v1/me/today", headers=as_member("MBR-005")).json()
    steps = [e for e in body["evidence"] if e["label"] == "Steps"]
    assert [e["date"] for e in steps] == ["2026-11-24", "2026-11-25", "2026-11-26"]
    assert steps[0]["source_ids"] == ["band:steps:2026-11-24"]


def test_earlier_as_of_date(client):
    # On 26 Nov Rohan had slept 6 h 29 min, so no short-sleep rule.
    body = client.get(
        "/api/v1/me/today", params={"as_of": "2026-11-26"}, headers=as_member("MBR-001")
    ).json()
    assert body["rule"] != 3


def test_missing_and_unknown_member(client):
    assert client.get("/api/v1/me/today").status_code == 401
    assert client.get("/api/v1/me/today", headers=as_member("MBR-999")).status_code == 401


def test_member_directory(client):
    members = client.get("/api/v1/members").json()
    assert [m["id"] for m in members] == ["MBR-001", "MBR-002", "MBR-003", "MBR-004", "MBR-005"]


def test_band_history_before_coverage_is_empty_not_guessed(client):
    res = client.get(
        "/api/v1/me/band",
        params={"start": "2025-11-27", "end": "2025-11-27", "metrics": ["resting_heart_rate"]},
        headers=as_member("MBR-003"),
    ).json()
    assert res["readings"] == []
    assert res["coverage_start"] == "2026-09-29"


def test_band_history_range_is_capped(client):
    res = client.get(
        "/api/v1/me/band",
        params={"start": "2026-01-01", "end": "2026-11-27"},
        headers=as_member("MBR-003"),
    )
    assert res.status_code == 422


def test_records_endpoints(client):
    h = as_member("MBR-003")
    assert client.get("/api/v1/me/protocol", headers=h).json()["id"] == "PLN-003"
    bios = client.get("/api/v1/me/biomarkers", headers=h).json()
    assert bios and all(b["id"].startswith("RES-") for b in bios)
    assert client.get("/api/v1/me/youage", headers=h).status_code == 200
    assert "health_goals" in client.get("/api/v1/me/intake", headers=h).json()["answers"]
