"""Chat turn handling: store the question, decide the route, store the outcome.

    member sends -> chat_queries row (committed first, so it is never lost)
                 -> code check        -> escalation / refusal response
                 -> model call        -> answer / partial / not_in_data
                                      -> checks fail   -> fallback response
                                      -> model flags   -> escalation response
                                      -> timeout/error -> timeout / error response

Every outcome is a new chat_responses row; nothing is updated. Retries:

- The UI sends a client_query_id with each message and re-sends the same id
  on retry. If that question already has a delivered reply, it is returned
  as-is (no second question, no second model call).
- If its last attempt failed (error/timeout), a retry runs it again and adds
  a new response row.
- If it has no response yet and is recent, the first request is still
  running: QueryInFlight (HTTP 409), and the UI retries shortly.
- History shows only questions with a delivered reply.
"""

import time
import uuid
from datetime import UTC, date, datetime

from sqlalchemy.ext.asyncio import AsyncSession

from app.audit import crud as audit
from app.band import crud as band
from app.chat import crud
from app.chat.context import build_member_context, reading_fact
from app.chat.crud import latest_delivered
from app.chat.llm import (
    AnswerStatus,
    HistoryTurn,
    LLMProvider,
    LLMRequest,
    ProviderNotConfigured,
    ProviderRefused,
    ProviderTimeout,
    ToolOutput,
)
from app.chat.models import (
    ChatQuery,
    ChatResponse,
    ChatSession,
    HandledBy,
    ResponseAuthor,
    ResponseKind,
)
from app.chat.safety import (
    PrecheckResult,
    PrecheckRoute,
    SafetyContext,
    check,
    check_answer,
    escalation_reply,
    protocol_item_names,
)
from app.chat.schemas import QueryCreate, ResponseOut, SendResult, TurnOut
from app.clinical import crud as clinical
from app.core.config import Settings
from app.core.formatting import fmt_date
from app.escalations import crud as escalations
from app.escalations.models import EscalationCategory, EscalationSource, Urgency
from app.members import crud as members
from app.members.models import Member
from app.today.service import build_today


class ChatError(Exception):
    pass


class SessionNotFound(ChatError):
    pass


class QueryInFlight(ChatError):
    pass


class QuerySessionMismatch(ChatError):
    pass


TEXT_TIMEOUT = "That took too long and didn't finish. Please try again."

TEXT_ERROR = "Something went wrong and your question wasn't answered. Please try again."

TEXT_LOST = "Your earlier attempt didn't finish. Trying again."

TEXT_NOT_CONFIGURED = (
    "The AI concierge isn't switched on in this build yet, so I can't answer general questions. "
    "Questions about emergencies, medicines, symptoms, pregnancy or diagnosis are still checked "
    "and sent to your physician."
)

TEXT_CHECKS_FAILED = (
    "I couldn't give you a reliable answer to that from your data, so I won't guess. Try "
    "rephrasing, or ask your physician."
)

STATUS_TO_KIND = {
    AnswerStatus.answered: ResponseKind.answer,
    AnswerStatus.partial: ResponseKind.partial,
    AnswerStatus.not_in_data: ResponseKind.not_in_data,
}


def response_out(r: ChatResponse) -> ResponseOut:
    return ResponseOut.model_validate(r)


def turn_out(query: ChatQuery, response: ChatResponse, physician: list[ChatResponse]) -> TurnOut:
    return TurnOut(
        query_id=query.id,
        seq=query.seq,
        question=query.text,
        asked_at=query.created_at,
        as_of_date=query.as_of_date,
        response=response_out(response),
        physician_replies=[response_out(p) for p in physician],
    )


def _result(session: ChatSession, query: ChatQuery, response: ChatResponse) -> SendResult:
    delivered = response.delivered
    physician = [r for r in query.responses if r.author == ResponseAuthor.physician]
    return SendResult(
        query_id=query.id,
        session_id=session.id,
        delivered=delivered,
        retryable=not delivered,
        response=response_out(response),
        turn=turn_out(query, response, physician) if delivered else None,
    )


class ChatPipeline:
    def __init__(self, provider: LLMProvider, settings: Settings):
        self.provider = provider
        self.settings = settings

    # ----- entry point -------------------------------------------------------
    async def send(
        self, db: AsyncSession, member: Member, session_id: uuid.UUID, payload: QueryCreate
    ) -> SendResult:
        session = await crud.get_session(db, member.id, session_id, for_update=True)
        if session is None:
            raise SessionNotFound()

        query = await crud.get_query_by_client_id(db, member.id, payload.client_query_id)
        if query is not None:
            if query.session_id != session.id:
                raise QuerySessionMismatch()
            delivered = latest_delivered(query)
            if delivered is not None:
                await db.commit()
                return _result(session, query, delivered)
            if not query.responses:
                age = (datetime.now(UTC) - query.created_at).total_seconds()
                if age < self.settings.pending_query_stale_seconds:
                    await db.rollback()
                    raise QueryInFlight()
                await crud.add_response(
                    db,
                    query,
                    author=ResponseAuthor.system,
                    kind=ResponseKind.timeout,
                    handled_by=HandledBy.system,
                    text=TEXT_LOST,
                    error_detail="no response recorded; earlier request presumed lost",
                )
        else:
            as_of = payload.as_of or self.settings.default_as_of
            query = await crud.create_query(
                db, session, payload.client_query_id, payload.text, as_of
            )
        await db.commit()  # the question is durable before any slow work

        response = await self._respond(db, member, session, query)
        await db.commit()
        return _result(session, query, response)

    async def retry(self, db: AsyncSession, member: Member, query_id: uuid.UUID) -> SendResult:
        query = await crud.get_query(db, member.id, query_id)
        if query is None:
            raise SessionNotFound()
        payload = QueryCreate(
            client_query_id=query.client_query_id, text=query.text, as_of=query.as_of_date
        )
        return await self.send(db, member, query.session_id, payload)

    # ----- routing -----------------------------------------------------------
    async def _respond(
        self, db: AsyncSession, member: Member, session: ChatSession, query: ChatQuery
    ) -> ChatResponse:
        physician = member.physician.display_name
        protocol = await clinical.get_active_protocol(db, member.id)
        intake = await clinical.get_intake(db, member.id)
        outside = (intake.answers.get("supplements_outside_protocol") if intake else None) or ""
        extra_items = (
            []
            if outside.lower().startswith(("not recorded", "none"))
            else [outside.split(",")[0].split()[0]]
        )
        safety = SafetyContext(
            member_id=member.id,
            physician_name=physician,
            other_members=await members.other_member_identifiers(db, member.id),
            protocol_items=protocol_item_names(protocol.body if protocol else None, extra_items),
        )

        hit = check(query.text, safety)
        if hit is not None:
            return await self._code_check_response(db, member, query, hit)

        return await self._model_response(db, member, session, query, safety)

    async def _escalate(
        self,
        db: AsyncSession,
        member: Member,
        query: ChatQuery,
        source: EscalationSource,
        category: EscalationCategory,
        urgency: Urgency,
        rule: str,
    ):
        escalation = await escalations.create_escalation(
            db,
            member_id=member.id,
            physician_id=member.physician_id,
            source=source,
            category=category,
            urgency=urgency,
            as_of_date=query.as_of_date,
            reason=f"Chat question matched the {category.value} red flag ({rule}).",
            query_id=query.id,
        )
        audit.log(
            db,
            actor="system:chat",
            member_id=member.id,
            action="escalate",
            detail={"escalation_id": str(escalation.id), "rule": rule, "source": source.value},
        )
        return escalation

    async def _code_check_response(
        self, db: AsyncSession, member: Member, query: ChatQuery, hit: PrecheckResult
    ) -> ChatResponse:
        if hit.route == PrecheckRoute.refuse:
            audit.log(
                db,
                actor="system:chat",
                member_id=member.id,
                action="refuse_other_member",
                detail={"query_id": str(query.id)},
            )
            return await crud.add_response(
                db,
                query,
                author=ResponseAuthor.system,
                kind=ResponseKind.refusal,
                handled_by=HandledBy.code_check,
                text=hit.reply,
                checks={"precheck": hit.rule},
            )
        escalation = await self._escalate(
            db,
            member,
            query,
            EscalationSource.chat_code_check,
            hit.category,
            hit.urgency,
            hit.rule,
        )
        return await crud.add_response(
            db,
            query,
            author=ResponseAuthor.system,
            kind=ResponseKind.escalation,
            handled_by=HandledBy.code_check,
            text=hit.reply,
            escalation_id=escalation.id,
            checks={"precheck": hit.rule},
        )

    async def _model_response(
        self,
        db: AsyncSession,
        member: Member,
        session: ChatSession,
        query: ChatQuery,
        safety: SafetyContext,
    ) -> ChatResponse:
        started = time.monotonic()
        as_of: date = query.as_of_date
        today = await build_today(db, member, as_of, persist=False)
        context = await build_member_context(
            db, member, as_of, today, self.settings.context_daily_days
        )
        history = [
            HistoryTurn(question=t.query.text, answer=t.response.text)
            for t in await crud.delivered_turns(db, session)
            if t.query.id != query.id
        ][-self.settings.chat_history_turns :]
        audit.log(
            db,
            actor="system:chat",
            member_id=member.id,
            action="build_context",
            detail={
                "query_id": str(query.id),
                "facts": len(context.facts),
                "band_window": [d.isoformat() for d in context.band_window or ()],
                "history_turns": len(history),
            },
        )

        def elapsed() -> int:
            return int((time.monotonic() - started) * 1000)

        async def band_history(metrics: list[str] | None, start: str, end: str) -> ToolOutput:
            return await _band_history_tool(db, member, as_of, metrics, start, end)

        try:
            result = await self.provider.answer(
                LLMRequest(
                    context=context,
                    history=history,
                    question=query.text,
                    timeout_seconds=self.settings.llm_timeout_seconds,
                    band_history=band_history,
                )
            )
        except ProviderNotConfigured:
            return await crud.add_response(
                db,
                query,
                author=ResponseAuthor.system,
                kind=ResponseKind.fallback,
                handled_by=HandledBy.system,
                text=TEXT_NOT_CONFIGURED,
                latency_ms=elapsed(),
            )
        except ProviderTimeout:
            return await crud.add_response(
                db,
                query,
                author=ResponseAuthor.system,
                kind=ResponseKind.timeout,
                handled_by=HandledBy.system,
                text=TEXT_TIMEOUT,
                model=self.provider.name,
                latency_ms=elapsed(),
            )
        except ProviderRefused as exc:
            return await crud.add_response(
                db,
                query,
                author=ResponseAuthor.system,
                kind=ResponseKind.fallback,
                handled_by=HandledBy.model,
                text=TEXT_CHECKS_FAILED,
                error_detail=f"model refused: {exc}",
                model=self.provider.name,
                latency_ms=elapsed(),
            )
        except Exception as exc:  # noqa: BLE001 - any provider failure becomes an error row
            return await crud.add_response(
                db,
                query,
                author=ResponseAuthor.system,
                kind=ResponseKind.error,
                handled_by=HandledBy.system,
                text=TEXT_ERROR,
                error_detail=type(exc).__name__,
                model=self.provider.name,
                latency_ms=elapsed(),
            )

        usage = dict(
            model=result.model,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            cache_read_tokens=result.cache_read_tokens,
            tool_calls=result.tool_calls or None,
        )

        if result.safety_flag:
            category = EscalationCategory(result.safety_flag)
            urgency = (
                Urgency.urgent if category == EscalationCategory.emergency else Urgency.routine
            )
            escalation = await self._escalate(
                db,
                member,
                query,
                EscalationSource.chat_ai_flag,
                category,
                urgency,
                f"model:{category.value}",
            )
            return await crud.add_response(
                db,
                query,
                author=ResponseAuthor.system,
                kind=ResponseKind.escalation,
                handled_by=HandledBy.model,
                text=escalation_reply(category, safety.physician_name),
                escalation_id=escalation.id,
                latency_ms=elapsed(),
                **usage,
            )

        facts = {**context.facts, **result.extra_facts}
        other_terms = [t for _, first, last in safety.other_members for t in (first, last)]
        checked = check_answer(result.answer, result.cited_ids, facts, other_terms)
        if not checked.passed:
            return await crud.add_response(
                db,
                query,
                author=ResponseAuthor.system,
                kind=ResponseKind.fallback,
                handled_by=HandledBy.model,
                text=TEXT_CHECKS_FAILED,
                checks={"passed": False, "failures": checked.failures, **checked.details},
                error_detail="post-answer checks failed",
                latency_ms=elapsed(),
                **usage,
            )

        citations = [
            {
                "source_id": facts[c].source_id,
                "label": facts[c].label,
                "date": facts[c].day.isoformat() if facts[c].day else None,
            }
            for c in dict.fromkeys(result.cited_ids)
        ]
        return await crud.add_response(
            db,
            query,
            author=ResponseAuthor.assistant,
            kind=STATUS_TO_KIND[result.status],
            handled_by=HandledBy.model,
            text=result.answer,
            citations=citations,
            checks={"passed": True},
            latency_ms=elapsed(),
            **usage,
        )


async def _band_history_tool(
    db: AsyncSession,
    member: Member,
    as_of: date,
    metrics: list[str] | None,
    start: str,
    end: str,
) -> ToolOutput:
    """Runs get_band_history for the member in this session (never one the model names)."""
    try:
        start_d, end_d = date.fromisoformat(start), date.fromisoformat(end)
    except ValueError as exc:
        raise band.ToolInputError("dates must be YYYY-MM-DD") from exc
    if start_d > as_of:
        raise band.ToolInputError(f"start is after today ({as_of.isoformat()})")
    out = await band.get_band_history(db, member, as_of, metrics, start_d, end_d)
    facts = [reading_fact(r) for r in out.readings]
    cov_start, cov_end = out.coverage
    coverage = (
        f"Band data on record: {fmt_date(cov_start)} to {fmt_date(cov_end)}."
        if cov_start
        else "No Band data on record."
    )
    if not facts:
        return ToolOutput(
            f"No readings between {fmt_date(out.start)} and {fmt_date(out.end)}. {coverage}", []
        )
    lines = [f"Readings {fmt_date(out.start)} to {fmt_date(out.end)}. {coverage}"]
    lines += [f"[{f.source_id}] {f.text}" for f in facts]
    return ToolOutput("\n".join(lines), facts)
