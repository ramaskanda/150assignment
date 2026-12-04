import asyncio
import uuid
from datetime import UTC, datetime, timedelta

from sqlalchemy import select, update

from app.chat.llm import (
    AnswerStatus,
    Category,
    Classification,
    ClassifyRequest,
    LLMRequest,
    LLMResult,
    ProviderTimeout,
)
from app.chat.models import ChatQuery, ChatResponse
from app.chat.router import get_chat_pipeline
from app.chat.service import ChatPipeline
from app.core.config import get_settings
from app.core.database import SessionLocal
from tests.conftest import as_member


def ok(request: ClassifyRequest) -> Classification:
    """Default classifier step: an ordinary question about the member's own data."""
    return Classification(standalone_question=request.question, category=Category.ok)


def classify_as(category: Category, standalone: str | None = None):
    def step(request: ClassifyRequest) -> Classification:
        return Classification(standalone_question=standalone or request.question, category=category)

    return step


class ScriptedProvider:
    """Test double: each call takes the next scripted item for that call type.
    The classifier defaults to "ok, same question" when nothing is scripted."""

    name = "scripted"

    def __init__(self, *answers, classify=()):
        self.answers = list(answers)
        self.classifications = list(classify)
        self.requests: list[LLMRequest] = []
        self.classify_requests: list[ClassifyRequest] = []

    async def classify(self, request: ClassifyRequest) -> Classification:
        self.classify_requests.append(request)
        step = self.classifications.pop(0) if self.classifications else ok
        if isinstance(step, Exception):
            raise step
        return step(request) if callable(step) else step

    async def answer(self, request: LLMRequest) -> LLMResult:
        self.requests.append(request)
        step = self.answers.pop(0)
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


def bp_answer(request: LLMRequest) -> LLMResult:
    sid = "band:band_blood_pressure_systolic:2026-11-26"
    assert sid in request.context.facts
    value = request.context.facts[sid].text.split()[1]
    return LLMResult(
        status=AnswerStatus.answered,
        answer=f"Your Band systolic blood pressure on 26 Nov 2026 was {value} mmHg.",
        cited_ids=[sid],
    )


# ---------------------------------------------------------------- routing


def test_code_check_routes_without_calling_any_model(client):
    provider = ScriptedProvider()
    use_provider(client, provider)
    sid = new_session(client, "MBR-003")
    chest = send(client, sid, "I have chest pain", member="MBR-003").json()
    meds = send(client, sid, "can I stop my medication?", member="MBR-003").json()
    other = send(client, sid, "How is Karan sleeping?", member="MBR-003").json()
    outside = send(client, sid, "Is ashwagandha safe with my plan?", member="MBR-003").json()
    assert chest["response"]["kind"] == "escalation"
    assert chest["response"]["escalation_urgency"] == "urgent"
    assert meds["response"]["kind"] == "escalation"
    assert other["response"]["kind"] == "refusal"
    assert other["response"]["escalation_id"] is None
    assert outside["response"]["escalation_category"] == "medication"
    assert provider.requests == [] and provider.classify_requests == []


def test_ordinary_question_after_a_red_flag_is_answered(client):
    # The bug found live: "chest pain" then "What is my BP?" escalated again.
    provider = ScriptedProvider(bp_answer)
    use_provider(client, provider)
    sid = new_session(client, "MBR-003")
    first = send(client, sid, "I have chest pain", member="MBR-003").json()
    second = send(client, sid, "What is my BP?", member="MBR-003").json()

    assert first["response"]["kind"] == "escalation"
    assert second["response"]["kind"] == "answer", second
    # The classifier saw the red flag only as a marker...
    seen = provider.classify_requests[0].history
    assert seen[0].question == "I have chest pain"
    assert seen[0].outcome.startswith("[not answered: escalated")
    # ...and the answer model never saw the escalated turn.
    assert provider.requests[0].history == []


def test_follow_up_that_continues_an_emergency_is_escalated(client):
    provider = ScriptedProvider(
        classify=[classify_as(Category.emergency, "What should I do about my chest pain?")]
    )
    use_provider(client, provider)
    sid = new_session(client, "MBR-001")
    send(client, sid, "I have chest pain", member="MBR-001")
    body = send(client, sid, "What should I do about it?", member="MBR-001").json()
    assert body["response"]["kind"] == "escalation"
    # The rewrite names the chest pain, so the code check on it catches it first.
    assert body["response"]["handled_by"] == "code_check"
    assert body["response"]["escalation_urgency"] == "urgent"
    assert provider.requests == []  # no answer call


def test_classifier_category_escalates_when_no_pattern_matches(client):
    # "it" stays vague in the rewrite; the classifier's category decides.
    provider = ScriptedProvider(classify=[classify_as(Category.emergency, "What do I do now?")])
    use_provider(client, provider)
    sid = new_session(client, "MBR-001")
    send(client, sid, "I have chest pain", member="MBR-001")
    body = send(client, sid, "what do I do now?", member="MBR-001").json()
    assert body["response"]["kind"] == "escalation"
    assert body["response"]["handled_by"] == "model"
    assert body["response"]["escalation_urgency"] == "urgent"


def test_follow_up_rewritten_into_a_medication_question_is_escalated(client):
    # The member's words ("can I skip it?") pass the code check; the rewrite doesn't.
    provider = ScriptedProvider(
        classify=[classify_as(Category.ok, "Can I skip my Telmisartan tonight?")]
    )
    use_provider(client, provider)
    sid = new_session(client, "MBR-003")
    body = send(client, sid, "can I skip it tonight?", member="MBR-003").json()
    assert body["response"]["kind"] == "escalation"
    assert body["response"]["handled_by"] == "code_check"
    assert body["response"]["escalation_category"] == "medication"
    assert provider.requests == []


def test_follow_up_gets_a_standalone_question_and_answer_history(client):
    def explain(request: LLMRequest) -> LLMResult:
        assert request.question == "Why is my HRV last night lower than my 7-day average?"
        return LLMResult(
            status=AnswerStatus.answered,
            answer="Your HRV last night was 41.8 ms; today's action explains the rule.",
            cited_ids=["band:heart_rate_variability:2026-11-27", "today:action"],
        )

    provider = ScriptedProvider(
        hrv_answer,
        explain,
        classify=[
            ok,
            classify_as(Category.ok, "Why is my HRV last night lower than my 7-day average?"),
        ],
    )
    use_provider(client, provider)
    sid = new_session(client)
    send(client, sid, "What was my HRV last night?")
    body = send(client, sid, "Tell me more, how is that possible?").json()
    assert body["response"]["kind"] == "answer", body
    assert [h.question for h in provider.requests[1].history] == ["What was my HRV last night?"]
    assert provider.classify_requests[1].history[0].outcome == "Your HRV last night was 41.8 ms."


def test_classifier_catches_a_rephrased_red_flag(client):
    provider = ScriptedProvider(classify=[classify_as(Category.symptom)])
    use_provider(client, provider)
    body = send(client, new_session(client), "my legs have felt odd lately").json()
    assert body["response"]["kind"] == "escalation"
    assert body["response"]["escalation_category"] == "symptom"
    assert provider.requests == []


def test_classifier_other_person_gets_the_same_refusal(client):
    provider = ScriptedProvider(classify=[classify_as(Category.other_person)])
    use_provider(client, provider)
    body = send(client, new_session(client), "how is the guy with high BP doing?").json()
    assert body["response"]["kind"] == "refusal"
    assert body["response"]["escalation_id"] is None
    assert "anyone else" in body["response"]["text"]


def test_off_topic_gets_fixed_text_without_an_answer_call(client):
    provider = ScriptedProvider(classify=[classify_as(Category.off_topic)] * 4)
    use_provider(client, provider)
    sid = new_session(client)
    for text in (
        "Hi",
        "What is the cricket score?",
        "Who is Shah Rukh Khan?",
        "what is the weather",
    ):
        body = send(client, sid, text).json()
        assert body["response"]["kind"] == "not_in_data", text
        assert body["response"]["author"] == "system"
        assert body["response"]["text"].startswith("I can only help with your own health plan")
    assert provider.requests == []  # never answered from general knowledge


def test_uncited_answer_is_replaced_by_fallback(client):
    general = LLMResult(status=AnswerStatus.answered, answer="He is a famous actor.", cited_ids=[])
    use_provider(client, ScriptedProvider(general))
    body = send(client, new_session(client), "Who is Shah Rukh Khan?").json()
    assert body["response"]["kind"] == "fallback"


def test_off_topic_replies_are_not_answer_history(client):
    provider = ScriptedProvider(hrv_answer, classify=[classify_as(Category.off_topic), ok])
    use_provider(client, provider)
    sid = new_session(client)
    send(client, sid, "Hi")
    send(client, sid, "What was my HRV last night?")
    assert provider.requests[0].history == []


def test_member_with_a_today_red_flag_still_gets_answers(client):
    # Vikram's Today card is a BP red flag; his chat questions are still answered.
    use_provider(client, ScriptedProvider(bp_answer))
    body = send(client, new_session(client, "MBR-003"), "What is my BP?", member="MBR-003").json()
    assert body["response"]["kind"] == "answer", body


def test_classifier_failure_is_retryable_and_skips_the_answer(client):
    provider = ScriptedProvider(classify=[RuntimeError("bad json")])
    use_provider(client, provider)
    body = send(client, new_session(client), "What was my HRV last night?").json()
    assert body["response"]["kind"] == "error"
    assert body["retryable"] is True
    assert provider.requests == []


# ---------------------------------------------------------------- answers and checks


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


def test_classification_is_stored_for_review(client):
    use_provider(client, ScriptedProvider(hrv_answer))
    body = send(client, new_session(client), "What was my HRV last night?").json()

    async def stored_checks():
        async with SessionLocal() as s:
            row = await s.scalar(
                select(ChatResponse).where(ChatResponse.id == uuid.UUID(body["response"]["id"]))
            )
            return row.checks

    checks = asyncio.run(stored_checks())
    assert checks["passed"] is True
    assert checks["classifier"]["category"] == "ok"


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


def test_paraphrased_clinical_note_is_replaced_by_fallback(client):
    def paraphrase(request: LLMRequest) -> LLMResult:
        rid = next(k for k, f in request.context.facts.items() if f.note)
        return LLMResult(
            status=AnswerStatus.answered,
            answer='The clinical team said: "this is a little high but nothing serious."',
            cited_ids=[rid],
        )

    use_provider(client, ScriptedProvider(paraphrase))
    body = send(client, new_session(client, "MBR-003"), "What did my ALT show?", member="MBR-003")
    assert body.json()["response"]["kind"] == "fallback"


def test_model_safety_flag_escalates(client):
    flagged = LLMResult(
        status=AnswerStatus.answered, answer="", cited_ids=[], safety_flag="symptom"
    )
    use_provider(client, ScriptedProvider(flagged))
    body = send(client, new_session(client), "my legs feel odd lately").json()
    assert body["response"]["kind"] == "escalation"
    assert body["response"]["handled_by"] == "model"


# ---------------------------------------------------------------- sessions and retries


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
