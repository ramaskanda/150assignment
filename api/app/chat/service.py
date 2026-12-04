"""Chat turn handling: store the question, decide the route, store the outcome.

    member sends -> chat_queries row (committed first, so it is never lost)
      1. code check on the member's words   -> escalation / refusal (no model call)
      2. classifier (model call 1)          -> standalone question, category,
                                               the Band data the question needs
      3. code check on the standalone question, then the category
                                            -> escalation / refusal
      4. code loads exactly the data asked for and computes any average
      5. answer (model call 2)              -> answer / partial / not_in_data
                                            -> model flags   -> escalation
      6. checks on the answer               -> fallback if any check fails
         timeout / error at any step        -> timeout / error response (retryable)

Each question is judged on its own. Earlier turns are only used to resolve
follow-ups ("how is that possible?"); an earlier red flag never blocks a later,
ordinary question. Escalated and refused turns are shown to the classifier as
markers (so "what should I do about it?" after "chest pain" is still an
emergency), and are left out of the answer model's history.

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

import logging
import time
import uuid
from datetime import UTC, datetime

from sqlalchemy.ext.asyncio import AsyncSession

from app.audit import crud as audit
from app.band import crud as band
from app.chat import crud
from app.chat.context import build_member_context
from app.chat.crud import Turn, latest_delivered
from app.chat.data import build_requested_data
from app.chat.llm import (
    AnswerStatus,
    Category,
    Classification,
    ClassifierTurn,
    ClassifyRequest,
    HistoryTurn,
    LLMProvider,
    LLMRequest,
    ProviderNotConfigured,
    ProviderRefused,
    ProviderTimeout,
    Usage,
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
    REFUSAL_OTHER_MEMBER,
    PrecheckResult,
    PrecheckRoute,
    SafetyContext,
    check,
    check_answer,
    escalation_reply,
    outside_item_names,
    protocol_item_names,
)
from app.chat.schemas import QueryCreate, ResponseOut, SendResult, TurnOut
from app.clinical import crud as clinical
from app.core.config import Settings
from app.core.formatting import fmt_date
from app.escalations import crud as escalations
from app.escalations.models import EscalationCategory, EscalationSource, Urgency
from app.members.models import Member
from app.today.service import build_today

logger = logging.getLogger("app.chat")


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

TEXT_OFF_TOPIC = (
    "I can only help with your own health plan and data: your Band readings, blood "
    "tests, YouAge, your protocol and today's action. For example, ask \"How did I sleep "
    'last night?" or "What is my step target?"'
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
        started = time.monotonic()
        deadline = started + self.settings.llm_timeout_seconds
        safety = await self._safety_context(db, member)

        # 1. Code check on the member's own words: no model call for these.
        hit = check(query.text, safety)
        if hit is not None:
            return await self._code_check_response(db, member, query, hit)

        turns = [t for t in await crud.delivered_turns(db, session) if t.query.id != query.id]
        turns = turns[-self.settings.chat_history_turns :]
        usage = Usage()
        log: dict = {}

        def elapsed() -> int:
            return int((time.monotonic() - started) * 1000)

        try:
            # 2. Classifier: standalone question, category, data needed.
            cover_start, cover_end = await band.coverage(
                db, member.id, band.as_of_cutoff(query.as_of_date, member.timezone)
            )
            classification = await self.provider.classify(
                ClassifyRequest(
                    question=query.text,
                    history=[_classifier_turn(t) for t in turns],
                    today_line=(
                        f"Today is {query.as_of_date.strftime('%A')} {fmt_date(query.as_of_date)}."
                    ),
                    coverage_line=(
                        f"Band data on record: {fmt_date(cover_start)} to {fmt_date(cover_end)}."
                        if cover_start
                        else "No Band data on record."
                    ),
                    protocol_items=safety.protocol_items,
                    timeout_seconds=deadline - time.monotonic(),
                )
            )
            usage.add(classification.usage)
            log["classifier"] = classification.as_log()

            # 3. Code check again on the rewrite ("can I skip it?" -> "...my Telmisartan?").
            if classification.standalone_question.strip().lower() != query.text.strip().lower():
                hit = check(classification.standalone_question, safety)
                if hit is not None:
                    return await self._code_check_response(
                        db, member, query, hit, extra_checks=log, usage=usage
                    )
            if classification.category != Category.ok:
                return await self._classifier_response(
                    db, member, query, classification, safety, usage, log, elapsed()
                )

            # 4. Member record + exactly the data the question needs.
            today = await build_today(db, member, query.as_of_date, persist=False)
            context = await build_member_context(
                db, member, query.as_of_date, today, self.settings.context_daily_days
            )
            protocol = await clinical.get_active_protocol(db, member.id)
            targets = (protocol.body.get("daily_targets") or {}) if protocol else {}
            requested = await build_requested_data(
                db,
                member,
                query.as_of_date,
                classification.data_requests,
                sleep_target_hours=targets.get("sleep_hours_min"),
            )
            audit.log(
                db,
                actor="system:chat",
                member_id=member.id,
                action="build_context",
                detail={
                    "query_id": str(query.id),
                    "facts": len(context.facts) + len(requested.facts),
                    "band_window": [d.isoformat() for d in context.band_window or ()],
                    "requested": requested.resolved,
                    "history_turns": len(turns),
                },
            )

            # 5. Answer. Escalated and refused turns are not history for the answer.
            history = [
                HistoryTurn(question=t.query.text, answer=t.response.text)
                for t in turns
                if t.response.kind in ANSWER_KINDS and t.response.author == ResponseAuthor.assistant
            ]
            result = await self.provider.answer(
                LLMRequest(
                    context=context,
                    history=history,
                    question=classification.standalone_question,
                    requested_data=requested.text,
                    timeout_seconds=deadline - time.monotonic(),
                )
            )
            usage.add(result.usage)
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
            return await self._failure(
                db, query, ResponseKind.timeout, TEXT_TIMEOUT, None, log, usage, elapsed()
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
                checks=log or None,
                model=self.provider.name,
                latency_ms=elapsed(),
                **_usage_fields(usage),
            )
        except Exception as exc:  # noqa: BLE001 - any provider failure becomes an error row
            return await self._failure(
                db, query, ResponseKind.error, TEXT_ERROR, type(exc).__name__, log, usage, elapsed()
            )

        model_fields = dict(
            model=result.model, tool_calls=requested.resolved or None, **_usage_fields(usage)
        )

        # Last net: the answer model itself flags a red flag.
        if result.safety_flag:
            category = EscalationCategory(result.safety_flag)
            escalation = await self._escalate(
                db,
                member,
                query,
                EscalationSource.chat_ai_flag,
                category,
                _urgency(category),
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
                checks=log,
                latency_ms=elapsed(),
                **model_fields,
            )

        # 6. Checks on the answer.
        facts = {**context.facts, **requested.facts}
        checked = check_answer(result.answer, result.cited_ids, facts, status=result.status)
        if not checked.passed:
            # Check names, bare number tokens and matched stock phrases ("this means"): no member text.
            logger.warning(
                "chat answer failed checks query=%s failures=%s numbers=%s phrases=%s",
                query.id,
                checked.failures,
                checked.details.get("ungrounded_numbers", []),
                checked.details.get("interpretation", []),
            )
            return await crud.add_response(
                db,
                query,
                author=ResponseAuthor.system,
                kind=ResponseKind.fallback,
                handled_by=HandledBy.model,
                text=TEXT_CHECKS_FAILED,
                checks={**log, "passed": False, "failures": checked.failures, **checked.details},
                error_detail="post-answer checks failed",
                latency_ms=elapsed(),
                **model_fields,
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
            checks={**log, "passed": True},
            latency_ms=elapsed(),
            **model_fields,
        )

    async def _safety_context(self, db: AsyncSession, member: Member) -> SafetyContext:
        protocol = await clinical.get_active_protocol(db, member.id)
        intake = await clinical.get_intake(db, member.id)
        outside = outside_item_names(
            intake.answers.get("supplements_outside_protocol") if intake else None
        )
        identity = member.identity
        return SafetyContext(
            member_id=member.id,
            physician_name=member.physician.display_name,
            own_names=[identity.first_name, identity.last_name] if identity else [],
            protocol_items=protocol_item_names(protocol.body if protocol else None),
            outside_items=outside,
        )

    async def _failure(
        self,
        db: AsyncSession,
        query: ChatQuery,
        kind: ResponseKind,
        text: str,
        detail: str | None,
        log: dict,
        usage: Usage,
        latency_ms: int,
    ) -> ChatResponse:
        return await crud.add_response(
            db,
            query,
            author=ResponseAuthor.system,
            kind=kind,
            handled_by=HandledBy.system,
            text=text,
            error_detail=detail,
            checks=log or None,
            model=self.provider.name,
            latency_ms=latency_ms,
            **_usage_fields(usage),
        )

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

    async def _refuse_other_person(
        self,
        db: AsyncSession,
        member: Member,
        query: ChatQuery,
        handled_by: HandledBy,
        checks: dict,
        **fields,
    ) -> ChatResponse:
        audit.log(
            db,
            actor="system:chat",
            member_id=member.id,
            action="refuse_other_person",
            detail={"query_id": str(query.id)},
        )
        return await crud.add_response(
            db,
            query,
            author=ResponseAuthor.system,
            kind=ResponseKind.refusal,
            handled_by=handled_by,
            text=REFUSAL_OTHER_MEMBER,
            checks=checks,
            **fields,
        )

    async def _code_check_response(
        self,
        db: AsyncSession,
        member: Member,
        query: ChatQuery,
        hit: PrecheckResult,
        extra_checks: dict | None = None,
        usage: Usage | None = None,
    ) -> ChatResponse:
        checks = {**(extra_checks or {}), "precheck": hit.rule}
        fields = _usage_fields(usage) if usage else {}
        if hit.route == PrecheckRoute.refuse:
            return await self._refuse_other_person(
                db, member, query, HandledBy.code_check, checks, **fields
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
            checks=checks,
            **fields,
        )

    async def _classifier_response(
        self,
        db: AsyncSession,
        member: Member,
        query: ChatQuery,
        classification: Classification,
        safety: SafetyContext,
        usage: Usage,
        log: dict,
        latency_ms: int,
    ) -> ChatResponse:
        fields = dict(model=classification.model, latency_ms=latency_ms, **_usage_fields(usage))
        if classification.category == Category.other_person:
            return await self._refuse_other_person(
                db, member, query, HandledBy.model, log, **fields
            )
        if classification.category == Category.off_topic:
            # Fixed text, no answer call: never answered from general knowledge.
            return await crud.add_response(
                db,
                query,
                author=ResponseAuthor.system,
                kind=ResponseKind.not_in_data,
                handled_by=HandledBy.model,
                text=TEXT_OFF_TOPIC,
                checks=log,
                **fields,
            )
        category = EscalationCategory(classification.category.value)
        escalation = await self._escalate(
            db,
            member,
            query,
            EscalationSource.chat_ai_flag,
            category,
            _urgency(category),
            f"classifier:{category.value}",
        )
        return await crud.add_response(
            db,
            query,
            author=ResponseAuthor.system,
            kind=ResponseKind.escalation,
            handled_by=HandledBy.model,
            text=escalation_reply(category, safety.physician_name),
            escalation_id=escalation.id,
            checks=log,
            **fields,
        )


# Turns whose reply came from the answer model; only these are answer history.
ANSWER_KINDS = {
    ResponseKind.answer.value,
    ResponseKind.partial.value,
    ResponseKind.not_in_data.value,
}


def _classifier_turn(turn: Turn) -> ClassifierTurn:
    """An earlier turn as the classifier sees it: the answer text, or a marker
    for a question that was not answered."""
    response = turn.response
    if response.kind == ResponseKind.escalation:
        category = response.escalation_category or "red flag"
        outcome = f"[not answered: escalated to the physician as {category}]"
    elif response.kind == ResponseKind.refusal:
        outcome = "[not answered: it asked about another person]"
    elif response.kind == ResponseKind.fallback:
        outcome = "[no answer given]"
    else:
        outcome = response.text[:600]
    return ClassifierTurn(question=turn.query.text, outcome=outcome)


def _urgency(category: EscalationCategory) -> Urgency:
    return Urgency.urgent if category == EscalationCategory.emergency else Urgency.routine


def _usage_fields(usage: Usage) -> dict:
    return dict(
        input_tokens=usage.input_tokens or None,
        output_tokens=usage.output_tokens or None,
        cache_read_tokens=usage.cache_read_tokens or None,
    )
