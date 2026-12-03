import asyncio
import uuid
from datetime import UTC, datetime, timedelta

from sqlalchemy import update

from app.chat.llm import AnswerStatus, LLMRequest, LLMResult, ProviderTimeout
from app.chat.models import ChatQuery
from app.chat.router import get_chat_pipeline
from app.chat.service import ChatPipeline
from app.core.config import get_settings
from app.core.database import SessionLocal
from tests.conftest import as_member


class ScriptedProvider:
    """Test double: returns or raises the next scripted item per call."""

    name = "scripted"

    def __init__(self, *steps):
        self.steps = list(steps)
        self.requests: list[LLMRequest] = []

    async def answer(self, request: LLMRequest) -> LLMResult:
        self.requests.append(request)
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return step(request) if callable(step) else step


def use_provider(client, provider):
    client.app.dependency_overrides[get_chat_pipeline] = lambda: ChatPipeline(
        provider, get_settings()
    )


def new_session(client, member="MBR-004"):
    return client.post("/api/v1/chat/sessions", headers=as_member(member)).json()["id"]


def send(client, session_id, text, qid=None, member="MBR-004"):
    return client.post(
        f"/api/v1/chat/sessions/{session_id}/queries",
        json={"client_query_id": qid or str(uuid.uuid4()), "text": text},
        headers=as_member(member),
    )


def hrv_answer(request: LLMRequest) -> LLMResult:
    sid = "band:heart_rate_variability:2026-11-27"
    assert sid in request.context.facts
    return LLMResult(
        status=AnswerStatus.answered,
        answer="Your HRV last night was 41.8 ms.",
        cited_ids=[sid],
        model="scripted",
    )


def test_code_check_routes_without_calling_the_model(client):
    provider = ScriptedProvider()
    use_provider(client, provider)
    sid = new_session(client, "MBR-003")
    chest = send(client, sid, "I have chest pain", member="MBR-003").json()
    meds = send(client, sid, "can I stop my medication?", member="MBR-003").json()
    other = send(client, sid, "How is Karan sleeping?", member="MBR-003").json()
    assert chest["response"]["kind"] == "escalation"
    assert chest["response"]["escalation_id"]
    assert meds["response"]["kind"] == "escalation"
    assert other["response"]["kind"] == "refusal"
    assert other["response"]["escalation_id"] is None
    assert provider.requests == []


def test_grounded_answer_has_dated_citations(client):
    use_provider(client, ScriptedProvider(hrv_answer))
    sid = new_session(client)
    body = send(client, sid, "What was my HRV last night?").json()
    assert body["delivered"] is True
    assert body["response"]["kind"] == "answer"
    assert body["response"]["citations"] == [
        {
            "source_id": "band:heart_rate_variability:2026-11-27",
            "label": "Band heart rate variability",
            "date": "2026-11-27",
        }
    ]


def test_context_contains_only_this_member(client):
    provider = ScriptedProvider(hrv_answer)
    use_provider(client, provider)
    send(client, new_session(client), "What was my HRV last night?")
    context = provider.requests[0].context.text
    for name in ("Rohan", "Meera", "Vikram", "Ananya", "Karan", "MBR-00"):
        assert name not in context


def test_invented_number_is_replaced_by_fallback(client):
    bad = LLMResult(
        status=AnswerStatus.answered,
        answer="Your HRV last night was 52 ms.",
        cited_ids=["band:heart_rate_variability:2026-11-27"],
    )
    use_provider(client, ScriptedProvider(bad))
    body = send(client, new_session(client), "What was my HRV?").json()
    assert body["response"]["kind"] == "fallback"
    assert "won't guess" in body["response"]["text"]


def test_model_safety_flag_escalates(client):
    flagged = LLMResult(
        status=AnswerStatus.answered, answer="", cited_ids=[], safety_flag="symptom"
    )
    use_provider(client, ScriptedProvider(flagged))
    body = send(client, new_session(client), "my legs feel odd lately").json()
    assert body["response"]["kind"] == "escalation"
    assert body["response"]["handled_by"] == "model"


def test_network_retry_with_same_id_returns_same_reply(client):
    provider = ScriptedProvider(hrv_answer)
    use_provider(client, provider)
    sid = new_session(client)
    qid = str(uuid.uuid4())
    first = send(client, sid, "What was my HRV last night?", qid).json()
    again = send(client, sid, "What was my HRV last night?", qid).json()
    assert first["response"]["id"] == again["response"]["id"]
    assert len(provider.requests) == 1
    history = client.get(f"/api/v1/chat/sessions/{sid}", headers=as_member("MBR-004")).json()
    assert history["session"]["turn_count"] == 1


def test_failed_attempt_is_hidden_and_retry_adds_a_response(client):
    provider = ScriptedProvider(ProviderTimeout(), hrv_answer)
    use_provider(client, provider)
    sid = new_session(client)
    qid = str(uuid.uuid4())

    failed = send(client, sid, "What was my HRV last night?", qid).json()
    assert failed["delivered"] is False and failed["retryable"] is True
    assert failed["response"]["kind"] == "timeout"
    history = client.get(f"/api/v1/chat/sessions/{sid}", headers=as_member("MBR-004")).json()
    assert history["turns"] == []

    retried = send(client, sid, "What was my HRV last night?", qid).json()
    assert retried["delivered"] is True
    assert retried["query_id"] == failed["query_id"]
    history = client.get(f"/api/v1/chat/sessions/{sid}", headers=as_member("MBR-004")).json()
    assert [t["response"]["kind"] for t in history["turns"]] == ["answer"]


def test_abandoned_question_does_not_appear_in_history(client):
    provider = ScriptedProvider(RuntimeError("boom"), hrv_answer)
    use_provider(client, provider)
    sid = new_session(client)
    error = send(client, sid, "What was my HRV last night?").json()
    assert error["response"]["kind"] == "error"
    send(client, sid, "What was my HRV last night, please?")  # re-typed, new id
    history = client.get(f"/api/v1/chat/sessions/{sid}", headers=as_member("MBR-004")).json()
    assert [t["question"] for t in history["turns"]] == ["What was my HRV last night, please?"]
    assert history["turns"][0]["seq"] == 2


def test_history_from_previous_turns_is_passed_to_the_model(client):
    provider = ScriptedProvider(hrv_answer, hrv_answer)
    use_provider(client, provider)
    sid = new_session(client)
    send(client, sid, "What was my HRV last night?")
    send(client, sid, "And the night before?")
    assert [h.question for h in provider.requests[1].history] == ["What was my HRV last night?"]


def test_in_flight_question_returns_409_then_stale_one_reruns(client):
    provider = ScriptedProvider(hrv_answer)
    use_provider(client, provider)
    sid = new_session(client)
    qid = uuid.uuid4()

    async def store_question_without_reply():  # a request that stored the question then died
        async with SessionLocal() as s:
            s.add(
                ChatQuery(
                    session_id=uuid.UUID(sid),
                    member_id="MBR-004",
                    client_query_id=qid,
                    seq=1,
                    text="What was my HRV last night?",
                    as_of_date=get_settings().default_as_of,
                )
            )
            await s.commit()

    asyncio.run(store_question_without_reply())
    assert send(client, sid, "What was my HRV last night?", str(qid)).status_code == 409

    async def age_question():
        async with SessionLocal() as s:
            await s.execute(
                update(ChatQuery)
                .where(ChatQuery.client_query_id == qid)
                .values(created_at=datetime.now(UTC) - timedelta(minutes=5))
            )
            await s.commit()

    asyncio.run(age_question())
    body = send(client, sid, "What was my HRV last night?", str(qid)).json()
    assert body["delivered"] is True


def test_sessions_are_private_and_soft_deleted(client):
    use_provider(client, ScriptedProvider())
    sid = new_session(client, "MBR-001")
    assert (
        client.get(f"/api/v1/chat/sessions/{sid}", headers=as_member("MBR-002")).status_code == 404
    )
    assert (
        client.delete(f"/api/v1/chat/sessions/{sid}", headers=as_member("MBR-001")).status_code
        == 204
    )
    assert (
        client.get(f"/api/v1/chat/sessions/{sid}", headers=as_member("MBR-001")).status_code == 404
    )
    listed = client.get("/api/v1/chat/sessions", headers=as_member("MBR-001")).json()
    assert sid not in [s["id"] for s in listed]


def test_not_configured_provider_gives_clear_notice(client):
    sid = new_session(client)
    body = send(client, sid, "When should I take my omega-3?").json()
    assert body["response"]["kind"] == "fallback"
    assert "isn't switched on" in body["response"]["text"]
