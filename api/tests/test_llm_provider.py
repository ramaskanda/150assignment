"""LiteLLMProvider against a fake completion function (no network, no API key).

Responses mimic LiteLLM's OpenAI-shaped ModelResponse, which is the same for
every provider it supports.
"""

import json
import re
import uuid
from datetime import date
from types import SimpleNamespace as NS

import litellm
import pytest

from app.band.crud import ToolInputError
from app.chat.context import Fact, MemberContext
from app.chat.llm import (
    TOOL_LIMIT_MESSAGE,
    AnswerStatus,
    HistoryTurn,
    LiteLLMProvider,
    LLMRequest,
    ProviderRefused,
    ProviderTimeout,
    ToolOutput,
    _supports_prompt_caching,
    get_provider,
)
from app.chat.router import get_chat_pipeline
from app.chat.service import ChatPipeline
from app.core.config import Settings, get_settings
from tests.conftest import as_member

# ---------------------------------------------------------------- fakes


def response(message, finish="stop", cached=0):
    return NS(
        model="provider/model-x",
        choices=[NS(finish_reason=finish, message=message)],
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
    return response(NS(role="assistant", content=body, tool_calls=None), finish)


def tool_call(*args_list, raw=False):
    calls = [
        NS(
            id=f"call_{i}",
            type="function",
            function=NS(name="get_band_history", arguments=a if raw else json.dumps(a)),
        )
        for i, a in enumerate(args_list)
    ]
    return response(NS(role="assistant", content=None, tool_calls=calls), "tool_calls")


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


def request(band_history=None, history=()):
    return LLMRequest(
        context=CONTEXT,
        history=list(history),
        question="How many steps did I do?",
        timeout_seconds=30,
        band_history=band_history,
    )


async def _no_tool(*args):
    return ToolOutput("", [])


def provider(fake, **kw):
    return LiteLLMProvider("openai/model-x", completion=fake, **kw)


# ---------------------------------------------------------------- unit tests


async def test_request_shape():
    fake = FakeCompletion(
        final(answer="3,296 steps on 26 Nov 2026.", cited=["band:steps:2026-11-26"])
    )
    history = [HistoryTurn("How did I sleep?", "You slept 7 h on 26 Nov 2026.")]
    result = await provider(fake).answer(request(band_history=_no_tool, history=history))

    assert result.status == AnswerStatus.answered
    assert result.cited_ids == ["band:steps:2026-11-26"]
    assert result.safety_flag is None
    assert result.model == "provider/model-x"

    sent = fake.calls[0]
    assert sent["model"] == "openai/model-x"
    assert sent["drop_params"] is True
    assert 0 < sent["timeout"] <= 30
    assert sent["response_format"]["json_schema"]["name"] == "concierge_answer"
    assert sent["tools"][0]["function"]["name"] == "get_band_history"
    assert "tool_choice" not in sent
    roles = [m["role"] for m in sent["messages"]]
    assert roles == ["system", "user", "assistant", "user"]
    # Plain string system prompt: rules first, then the member record.
    system = sent["messages"][0]["content"]
    assert system.index("You are the concierge") < system.index(CONTEXT.text)
    assert sent["messages"][-1]["content"] == "How many steps did I do?"


async def test_cache_breakpoints_on_shared_rules_and_member_context():
    fake = FakeCompletion(final(status="not_in_data"))
    await provider(fake, prompt_cache=True).answer(request())
    blocks = fake.calls[0]["messages"][0]["content"]
    assert blocks[0]["cache_control"] == {"type": "ephemeral"}
    assert blocks[1] == {
        "type": "text",
        "text": CONTEXT.text,
        "cache_control": {"type": "ephemeral"},
    }


def test_prompt_caching_detected_for_supported_models():
    # Guards the lookup itself: a wrong function name used to be swallowed and
    # silently turned caching off.
    assert _supports_prompt_caching("anthropic/claude-haiku-5-5") is True
    assert _supports_prompt_caching("not-a-provider/unknown-model") is False


async def test_no_cache_markers_when_unsupported():
    fake = FakeCompletion(final(status="not_in_data"))
    await provider(fake, prompt_cache=False).answer(request())
    assert isinstance(fake.calls[0]["messages"][0]["content"], str)


async def test_rules_text_is_identical_across_members():
    a, b = FakeCompletion(final(status="not_in_data")), FakeCompletion(final(status="not_in_data"))
    await provider(a, prompt_cache=True).answer(request())
    other = MemberContext("MBR-Y", date(2026, 11, 20), "# other record", {})
    await provider(b, prompt_cache=True).answer(LLMRequest(other, [], "hi", 30))
    assert a.calls[0]["messages"][0]["content"][0] == b.calls[0]["messages"][0]["content"][0]


async def test_settings_pass_through():
    fake = FakeCompletion(final(status="not_in_data"))
    await provider(
        fake,
        api_key="sk-test",
        api_base="http://localhost:11434",
        structured_output=False,
        extra_params={"reasoning_effort": "low"},
    ).answer(request())
    sent = fake.calls[0]
    assert sent["api_key"] == "sk-test"
    assert sent["api_base"] == "http://localhost:11434"
    assert sent["reasoning_effort"] == "low"
    assert "response_format" not in sent


def test_get_provider_from_settings():
    p = get_provider(Settings(llm_provider="litellm", llm_model="gemini/some-model"))
    assert isinstance(p, LiteLLMProvider) and p.model == "gemini/some-model"
    with pytest.raises(ValueError):
        get_provider(Settings(llm_provider="anthropic"))


async def test_no_tool_offered_without_callback():
    fake = FakeCompletion(final(status="not_in_data"))
    await provider(fake).answer(request(band_history=None))
    assert "tools" not in fake.calls[0]


async def test_tool_round_trip_adds_facts_and_sums_usage():
    fact = Fact("band:steps:2026-10-01", "Band steps", date(2026, 10, 1), "steps 8123 on 1 Oct")
    seen = []

    async def band_history(metrics, start, end):
        seen.append((metrics, start, end))
        return ToolOutput("[band:steps:2026-10-01] steps 8123 on 1 Oct", [fact])

    fake = FakeCompletion(
        tool_call({"metrics": ["steps"], "start": "2026-10-01", "end": "2026-10-01"}),
        final(answer="8,123 steps on 1 Oct 2026.", cited=["band:steps:2026-10-01"]),
    )
    result = await provider(fake).answer(request(band_history))

    assert seen == [(["steps"], "2026-10-01", "2026-10-01")]
    assert result.extra_facts == {"band:steps:2026-10-01": fact}
    assert result.tool_calls[0]["rows"] == 1
    assert result.input_tokens == 200 and result.output_tokens == 40
    second = fake.calls[1]["messages"]
    assert second[-2]["tool_calls"][0]["id"] == "call_0"  # assistant message echoed back
    assert second[-1] == {
        "role": "tool",
        "tool_call_id": "call_0",
        "name": "get_band_history",
        "content": "[band:steps:2026-10-01] steps 8123 on 1 Oct",
    }


async def test_tool_limit_per_question():
    calls = []

    async def band_history(metrics, start, end):
        calls.append(start)
        return ToolOutput("No readings.", [])

    args = {"metrics": ["steps"], "start": "2026-10-01", "end": "2026-10-02"}
    fake = FakeCompletion(tool_call(args, args, args), final(status="not_in_data"))
    result = await provider(fake).answer(request(band_history))

    assert len(calls) == 2
    tool_msgs = [m for m in fake.calls[1]["messages"] if m["role"] == "tool"]
    assert tool_msgs[2]["content"] == f"Error: {TOOL_LIMIT_MESSAGE}"
    assert fake.calls[1]["tool_choice"] == "none"
    assert result.status == AnswerStatus.not_in_data


@pytest.mark.parametrize(
    "args, expected",
    [
        ('{"metrics": ["steps"], "start": "2026-01-01", "end": "2026-11-27"}', "92 days"),
        ("{not json", "not valid JSON"),
    ],
)
async def test_bad_tool_input_is_reported_to_the_model(args, expected):
    async def band_history(metrics, start, end):
        raise ToolInputError("range is limited to 92 days")

    fake = FakeCompletion(tool_call(args, raw=True), final(status="not_in_data"))
    result = await provider(fake).answer(request(band_history))
    tool_msg = fake.calls[1]["messages"][-1]
    assert tool_msg["content"].startswith("Error:") and expected in tool_msg["content"]
    assert expected in result.tool_calls[0]["error"]


async def test_reply_wrapped_in_text_or_fences_still_parses():
    fake = FakeCompletion(final(answer="ok", cited=["band:steps:2026-11-26"], fenced=True))
    assert (await provider(fake).answer(request())).answer == "ok"


async def test_safety_flag_is_returned():
    fake = FakeCompletion(final(flag="medication"))
    assert (await provider(fake).answer(request())).safety_flag == "medication"


@pytest.mark.parametrize(
    "step",
    [
        final(finish="content_filter"),
        litellm.exceptions.ContentPolicyViolationError("blocked", "model-x", "openai"),
    ],
)
async def test_refusals_raise(step):
    with pytest.raises(ProviderRefused):
        await provider(FakeCompletion(step)).answer(request())


async def test_timeout_becomes_provider_timeout():
    exc = litellm.exceptions.Timeout("slow", "model-x", "openai")
    with pytest.raises(ProviderTimeout):
        await provider(FakeCompletion(exc)).answer(request())


@pytest.mark.parametrize(
    "bad",
    [
        response(NS(role="assistant", content="Sure! Your steps were fine.", tool_calls=None)),
        final(finish="length"),
    ],
)
async def test_unusable_output_raises(bad):
    with pytest.raises(RuntimeError):
        await provider(FakeCompletion(bad)).answer(request())


# ---------------------------------------------------------------- end to end


def use_provider(client, fake):
    client.app.dependency_overrides[get_chat_pipeline] = lambda: ChatPipeline(
        provider(fake), get_settings()
    )


def ask(client, member, text):
    sid = client.post("/api/v1/chat/sessions", headers=as_member(member)).json()["id"]
    return client.post(
        f"/api/v1/chat/sessions/{sid}/queries",
        json={"client_query_id": str(uuid.uuid4()), "text": text},
        headers=as_member(member),
    ).json()


def answer_from_tool_result(params):
    """Answers with the value the real tool returned, as a grounded model would."""
    text = params["messages"][-1]["content"]
    sid, value = re.search(r"\[(band:resting_heart_rate:2026-10-02)\] \S+ ([\d.]+)", text).groups()
    return final(answer=f"Your resting heart rate on 2 Oct 2026 was {value} bpm.", cited=[sid])


def test_old_band_question_uses_real_tool_and_passes_checks(client):
    fake = FakeCompletion(
        tool_call({"metrics": ["resting_heart_rate"], "start": "2026-10-02", "end": "2026-10-02"}),
        answer_from_tool_result,
    )
    use_provider(client, fake)
    body = ask(client, "MBR-003", "What was my resting heart rate on 2 Oct 2026?")

    assert body["response"]["kind"] == "answer", body
    assert body["response"]["handled_by"] == "model"
    assert body["response"]["citations"][0]["source_id"] == "band:resting_heart_rate:2026-10-02"
    assert body["response"]["citations"][0]["date"] == "2026-10-02"
    # The member record sent to the model has no names or member ids.
    system = fake.calls[0]["messages"][0]["content"]
    assert "MBR-" not in system and "Vikram" not in system


def test_tool_cannot_read_past_as_of_or_parse_bad_dates(client):
    fake = FakeCompletion(
        tool_call(
            {"metrics": ["steps"], "start": "2026-12-01", "end": "2026-12-02"},
            {"metrics": ["steps"], "start": "last week", "end": "today"},
        ),
        final(status="not_in_data", answer="I don't have that in your data."),
    )
    use_provider(client, fake)
    ask(client, "MBR-005", "How many steps did I do next week?")
    tool_msgs = [m for m in fake.calls[1]["messages"] if m["role"] == "tool"]
    assert "after today" in tool_msgs[0]["content"]
    assert "YYYY-MM-DD" in tool_msgs[1]["content"]


def test_refusal_is_a_safe_fallback(client):
    use_provider(client, FakeCompletion(final(finish="content_filter")))
    body = ask(client, "MBR-004", "What was my HRV last night?")
    assert body["delivered"] is True
    assert body["response"]["kind"] == "fallback"
