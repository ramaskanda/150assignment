"""LiteLLMProvider against a fake completion function (no network, no API key).

Responses mimic LiteLLM's OpenAI-shaped ModelResponse, which is the same for
every provider it supports. The end-to-end tests at the bottom run the real
pipeline (classifier -> code-loaded data -> answer -> checks) on seeded data.
"""

import json
import re
import uuid
from datetime import date
from types import SimpleNamespace as NS

import litellm
import pytest

from app.chat.context import MemberContext
from app.chat.llm import (
    CLASSIFIER_PROMPT,
    AnswerStatus,
    Category,
    ClassifierTurn,
    ClassifyRequest,
    HistoryTurn,
    LiteLLMProvider,
    LLMRequest,
    Period,
    ProviderRefused,
    ProviderTimeout,
    _supports_prompt_caching,
    get_provider,
)
from app.chat.router import get_chat_pipeline
from app.chat.service import ChatPipeline
from app.core.config import Settings, get_settings
from tests.conftest import as_member

# ---------------------------------------------------------------- fakes


def response(content, finish="stop", cached=0):
    return NS(
        model="provider/model-x",
        choices=[NS(finish_reason=finish, message=NS(role="assistant", content=content))],
        usage=NS(
            prompt_tokens=100,
            completion_tokens=20,
            prompt_tokens_details=NS(cached_tokens=cached),
        ),
    )


def final(status="answered", answer="", cited=(), flag="none", finish="stop", fenced=False):
    body = json.dumps(
        {"status": status, "answer": answer, "cited_ids": list(cited), "safety_flag": flag}
    )
    if fenced:
        body = f"Here you go:\n```json\n{body}\n```"
    return response(body, finish)


def classified(question="How many steps did I do?", category="ok", requests=(), reason="own data"):
    return response(
        json.dumps(
            {
                "standalone_question": question,
                "category": category,
                "reason": reason,
                "data_requests": [
                    {"start": None, "end": None, "aggregate": "none", **r} for r in requests
                ],
            }
        )
    )


class FakeCompletion:
    def __init__(self, *steps):
        self.steps = list(steps)
        self.calls: list[dict] = []

    async def __call__(self, **params):
        self.calls.append(json.loads(json.dumps(params, default=lambda o: o.__dict__)))
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return step(params) if callable(step) else step


CONTEXT = MemberContext(
    member_id="MBR-X",
    as_of=date(2026, 11, 27),
    text="# Member record\n[band:steps:2026-11-26] steps 3296 3,296 steps on 26 Nov 2026",
    facts={},
)


def answer_request(history=(), data=""):
    return LLMRequest(
        context=CONTEXT,
        history=list(history),
        question="How many steps did I do?",
        requested_data=data,
        timeout_seconds=30,
    )


def classify_request(history=(), question="How many steps did I do?"):
    return ClassifyRequest(
        question=question,
        history=list(history),
        today_line="Today is Friday 27 Nov 2026.",
        coverage_line="Band data on record: 29 Sep 2026 to 27 Nov 2026.",
        protocol_items=["telmisartan", "omega-3"],
        timeout_seconds=30,
    )


def provider(fake, **kw):
    return LiteLLMProvider("openai/model-x", completion=fake, **kw)


# ---------------------------------------------------------------- answer call


async def test_answer_request_shape():
    fake = FakeCompletion(
        final(answer="3,296 steps on 26 Nov 2026.", cited=["band:steps:2026-11-26"])
    )
    history = [HistoryTurn("How did I sleep?", "You slept 7 h on 26 Nov 2026.")]
    result = await provider(fake).answer(answer_request(history, data="[calc:x] value 5"))

    assert result.status == AnswerStatus.answered
    assert result.cited_ids == ["band:steps:2026-11-26"]
    assert result.safety_flag is None
    assert result.model == "provider/model-x"

    sent = fake.calls[0]
    assert sent["model"] == "openai/model-x"
    assert sent["drop_params"] is True
    assert 0 < sent["timeout"] <= 30
    assert sent["response_format"]["json_schema"]["name"] == "concierge_answer"
    # No tools: code loads the data, the model never chooses what to read.
    assert "tools" not in sent and "tool_choice" not in sent
    # No sampling parameters: current Claude models reject non-default values.
    assert "temperature" not in sent and "top_p" not in sent
    roles = [m["role"] for m in sent["messages"]]
    assert roles == ["system", "user", "assistant", "user"]
    system = sent["messages"][0]["content"]
    assert system.index("You are the concierge") < system.index("<member_record>")
    assert CONTEXT.text in system
    last = sent["messages"][-1]["content"]
    assert "<requested_data>\n[calc:x] value 5\n</requested_data>" in last
    assert last.endswith("Member's question: How many steps did I do?")


async def test_cache_breakpoints_on_rules_and_record_not_on_question_data():
    fake = FakeCompletion(final(status="not_in_data"))
    await provider(fake, prompt_cache=True).answer(answer_request(data="[calc:x] 5"))
    blocks = fake.calls[0]["messages"][0]["content"]
    assert blocks[0]["cache_control"] == {"type": "ephemeral"}
    assert blocks[1]["cache_control"] == {"type": "ephemeral"}
    assert CONTEXT.text in blocks[1]["text"]
    # Question-specific data sits after the breakpoints, so it never invalidates them.
    assert "[calc:x]" not in json.dumps(blocks)


def test_prompt_caching_detected_for_supported_models():
    # Guards the lookup itself: a wrong function name used to be swallowed and
    # silently turned caching off.
    assert _supports_prompt_caching("anthropic/claude-haiku-5-5") is True
    assert _supports_prompt_caching("not-a-provider/unknown-model") is False


async def test_no_cache_markers_when_unsupported():
    fake = FakeCompletion(final(status="not_in_data"))
    await provider(fake, prompt_cache=False).answer(answer_request())
    assert isinstance(fake.calls[0]["messages"][0]["content"], str)


async def test_rules_text_is_identical_across_members():
    a, b = FakeCompletion(final(status="not_in_data")), FakeCompletion(final(status="not_in_data"))
    await provider(a, prompt_cache=True).answer(answer_request())
    other = MemberContext("MBR-Y", date(2026, 11, 20), "# other record", {})
    await provider(b, prompt_cache=True).answer(LLMRequest(other, [], "hi"))
    assert a.calls[0]["messages"][0]["content"][0] == b.calls[0]["messages"][0]["content"][0]


async def test_settings_pass_through():
    fake = FakeCompletion(final(status="not_in_data"))
    await provider(
        fake,
        api_key="sk-test",
        api_base="http://localhost:11434",
        structured_output=False,
        extra_params={"reasoning_effort": "low"},
    ).answer(answer_request())
    sent = fake.calls[0]
    assert sent["api_key"] == "sk-test"
    assert sent["api_base"] == "http://localhost:11434"
    assert sent["reasoning_effort"] == "low"
    assert "response_format" not in sent


def test_get_provider_from_settings():
    p = get_provider(
        Settings(
            llm_provider="litellm",
            llm_model="gemini/some-model",
            llm_classifier_model="gemini/small-model",
        )
    )
    assert isinstance(p, LiteLLMProvider)
    assert p.model == "gemini/some-model" and p.classifier_model == "gemini/small-model"
    assert get_provider(Settings(llm_provider="litellm")).classifier_model == (Settings().llm_model)
    with pytest.raises(ValueError):
        get_provider(Settings(llm_provider="anthropic"))


async def test_reply_wrapped_in_text_or_fences_still_parses():
    fake = FakeCompletion(final(answer="ok", cited=["band:steps:2026-11-26"], fenced=True))
    assert (await provider(fake).answer(answer_request())).answer == "ok"


async def test_safety_flag_is_returned():
    fake = FakeCompletion(final(flag="medication"))
    assert (await provider(fake).answer(answer_request())).safety_flag == "medication"


@pytest.mark.parametrize(
    "step",
    [
        final(finish="content_filter"),
        final(finish="refusal"),
        litellm.exceptions.ContentPolicyViolationError("blocked", "model-x", "openai"),
    ],
)
async def test_refusals_raise(step):
    with pytest.raises(ProviderRefused):
        await provider(FakeCompletion(step)).answer(answer_request())


async def test_timeout_becomes_provider_timeout():
    exc = litellm.exceptions.Timeout("slow", "model-x", "openai")
    with pytest.raises(ProviderTimeout):
        await provider(FakeCompletion(exc)).answer(answer_request())


async def test_no_time_left_does_not_call_the_model():
    fake = FakeCompletion()
    request = answer_request()
    request.timeout_seconds = 0
    with pytest.raises(ProviderTimeout):
        await provider(fake).answer(request)
    assert fake.calls == []


@pytest.mark.parametrize(
    "bad",
    [
        response("Sure! Your steps were fine."),
        final(finish="length"),
    ],
)
async def test_unusable_output_raises(bad):
    with pytest.raises(RuntimeError):
        await provider(FakeCompletion(bad)).answer(answer_request())


# ---------------------------------------------------------------- classifier call


async def test_classifier_request_shape_and_parsing():
    fake = FakeCompletion(
        classified(
            "What was my average sleep over the last 7 days?",
            requests=[
                {"metric": "sleep_total_minutes", "period": "last_7_days", "aggregate": "mean"}
            ],
        )
    )
    history = [
        ClassifierTurn(
            "I have chest pain", "[not answered: escalated to the physician as emergency]"
        ),
        ClassifierTurn("What was my HRV last night?", "Your HRV was 41.8 ms on 27 Nov 2026."),
    ]
    result = await provider(fake, classifier_model="openai/small").classify(
        classify_request(history, "and my average sleep last week?")
    )

    assert result.category == Category.ok
    assert result.standalone_question == "What was my average sleep over the last 7 days?"
    assert result.data_requests[0].metric == "sleep_total_minutes"
    assert result.data_requests[0].period == Period.last_7_days
    assert result.usage.input_tokens == 100

    sent = fake.calls[0]
    assert sent["model"] == "openai/small"
    assert sent["response_format"]["json_schema"]["name"] == "message_classification"
    assert sent["messages"][0]["content"] == CLASSIFIER_PROMPT
    user = sent["messages"][1]["content"]
    assert "Today is Friday 27 Nov 2026." in user
    assert "telmisartan, omega-3" in user
    # Earlier red flags are visible as markers, so follow-ups can be judged...
    assert "[not answered: escalated to the physician as emergency]" in user
    # ...and the newest message is marked apart from them.
    assert user.endswith("<newest_message>\nand my average sleep last week?\n</newest_message>")


def test_classifier_prompt_judges_only_the_newest_message():
    assert "classify only what the NEWEST message asks" in CLASSIFIER_PROMPT
    assert '"chest pain" then "what is my BP?" is "ok"' in CLASSIFIER_PROMPT


async def test_classifier_drops_invalid_requests_instead_of_guessing():
    fake = FakeCompletion(
        classified(
            requests=[
                {"metric": "steps", "period": "last_7_days"},
                {"metric": "weight", "period": "last_7_days"},  # not a Band metric
                {"metric": "steps", "period": "fortnight"},  # not a period
            ]
        )
    )
    result = await provider(fake).classify(classify_request())
    assert [r.metric for r in result.data_requests] == ["steps"]
    assert len(result.dropped_requests) == 2


async def test_classifier_red_flag_categories():
    fake = FakeCompletion(classified("Can I skip my Telmisartan?", category="medication"))
    result = await provider(fake).classify(classify_request(question="can I skip it?"))
    assert result.category == Category.medication


async def test_classifier_extra_params_are_separate():
    fake = FakeCompletion(classified())
    await provider(
        fake, extra_params={"reasoning_effort": "high"}, classifier_extra_params={"x": 1}
    ).classify(classify_request())
    assert fake.calls[0]["x"] == 1 and "reasoning_effort" not in fake.calls[0]


async def test_unusable_classifier_output_raises():
    with pytest.raises(RuntimeError):
        await provider(FakeCompletion(response("ok"))).classify(classify_request())


# ---------------------------------------------------------------- end to end


def use_provider(client, fake):
    client.app.dependency_overrides[get_chat_pipeline] = lambda: ChatPipeline(
        provider(fake), get_settings()
    )


def ask(client, member, text, sid=None):
    sid = sid or client.post("/api/v1/chat/sessions", headers=as_member(member)).json()["id"]
    body = client.post(
        f"/api/v1/chat/sessions/{sid}/queries",
        json={"client_query_id": str(uuid.uuid4()), "text": text},
        headers=as_member(member),
    ).json()
    return sid, body


def quote_calc(params):
    """Answers with the calculated value the code supplied, as a grounded model would."""
    text = params["messages"][-1]["content"]
    sid, value = re.search(
        r"\[(calc:mean:sleep_total_minutes:[\d:-]+)\] .*?: ([\d.,]+ min \(\d+ h \d+ min\))", text
    ).groups()
    return final(answer=f"Your average sleep for 21-27 Nov 2026 was {value}.", cited=[sid])


def test_average_sleep_last_week_is_computed_by_code(client):
    fake = FakeCompletion(
        classified(
            "What was my average sleep over the last 7 days?",
            requests=[
                {"metric": "sleep_total_minutes", "period": "last_7_days", "aggregate": "mean"}
            ],
        ),
        quote_calc,
    )
    use_provider(client, fake)
    _, body = ask(client, "MBR-001", "What is my average sleep last week?")

    assert body["response"]["kind"] == "answer", body
    citation = body["response"]["citations"][0]
    assert citation["source_id"] == "calc:mean:sleep_total_minutes:2026-11-21:2026-11-27"
    assert citation["date"] == "2026-11-27"
    # The record sent to the model has no names or member ids.
    system = fake.calls[1]["messages"][0]["content"]
    assert "MBR-" not in system and "Rohan" not in system


def test_old_dates_are_loaded_by_code_not_a_tool(client):
    def answer(params):
        text = params["messages"][-1]["content"]
        sid, value = re.search(
            r"\[(band:resting_heart_rate:2026-10-02)\] \S+ ([\d.]+)", text
        ).groups()
        return final(answer=f"Your resting heart rate on 2 Oct 2026 was {value} bpm.", cited=[sid])

    fake = FakeCompletion(
        classified(
            "What was my resting heart rate on 2 Oct 2026?",
            requests=[
                {
                    "metric": "resting_heart_rate",
                    "period": "custom",
                    "start": "2026-10-02",
                    "end": "2026-10-02",
                }
            ],
        ),
        answer,
    )
    use_provider(client, fake)
    _, body = ask(client, "MBR-003", "What was my resting heart rate on 2 Oct 2026?")
    assert body["response"]["kind"] == "answer", body
    assert body["response"]["citations"][0]["date"] == "2026-10-02"


def test_dates_after_today_are_reported_as_unavailable(client):
    def answer(params):
        assert "not available (it is after today" in params["messages"][-1]["content"]
        return final(status="not_in_data", answer="There is no data for next week yet.")

    fake = FakeCompletion(
        classified(
            "How many steps will I do next week?",
            requests=[
                {"metric": "steps", "period": "custom", "start": "2026-12-01", "end": "2026-12-07"}
            ],
        ),
        answer,
    )
    use_provider(client, fake)
    _, body = ask(client, "MBR-005", "How many steps will I do next week?")
    assert body["response"]["kind"] == "not_in_data"


def test_refusal_is_a_safe_fallback(client):
    use_provider(client, FakeCompletion(classified(), final(finish="content_filter")))
    _, body = ask(client, "MBR-004", "What was my HRV last night?")
    assert body["delivered"] is True
    assert body["response"]["kind"] == "fallback"
