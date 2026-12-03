import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Response, status

from app.chat import crud
from app.chat.llm import get_provider
from app.chat.schemas import ChatHistoryOut, ChatSessionOut, QueryCreate, SendResult
from app.chat.service import (
    ChatPipeline,
    QueryInFlight,
    QuerySessionMismatch,
    SessionNotFound,
    turn_out,
)
from app.core.deps import AppSettings, CurrentMember

router = APIRouter(prefix="/chat", tags=["chat"])


def get_chat_pipeline(settings: AppSettings) -> ChatPipeline:
    return ChatPipeline(get_provider(settings), settings)


Pipeline = Annotated[ChatPipeline, Depends(get_chat_pipeline)]


@router.post("/sessions", response_model=ChatSessionOut, status_code=status.HTTP_201_CREATED)
def create_session(scope: CurrentMember) -> ChatSessionOut:
    session = crud.create_session(scope.db, scope.member.id)
    scope.db.commit()
    return ChatSessionOut.model_validate(session)


@router.get("/sessions", response_model=list[ChatSessionOut])
def list_sessions(scope: CurrentMember) -> list[ChatSessionOut]:
    return [ChatSessionOut.model_validate(s) for s in crud.list_sessions(scope.db, scope.member.id)]


@router.get("/sessions/{session_id}", response_model=ChatHistoryOut)
def get_history(session_id: uuid.UUID, scope: CurrentMember) -> ChatHistoryOut:
    """The conversation as the member sees it: delivered replies only."""
    session = crud.get_session(scope.db, scope.member.id, session_id)
    if session is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Session not found")
    turns = crud.delivered_turns(scope.db, session)
    return ChatHistoryOut(
        session=ChatSessionOut.model_validate(session),
        turns=[turn_out(t.query, t.response, t.physician_replies) for t in turns],
    )


@router.delete("/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_session(session_id: uuid.UUID, scope: CurrentMember) -> Response:
    """Soft delete: hidden from the member, kept for audit."""
    session = crud.get_session(scope.db, scope.member.id, session_id)
    if session is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Session not found")
    crud.soft_delete_session(scope.db, session)
    scope.db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


def _send_errors(exc: Exception) -> HTTPException:
    if isinstance(exc, SessionNotFound):
        return HTTPException(status.HTTP_404_NOT_FOUND, "Session or question not found")
    if isinstance(exc, QueryInFlight):
        return HTTPException(
            status.HTTP_409_CONFLICT, "This question is still being answered. Try again shortly."
        )
    if isinstance(exc, QuerySessionMismatch):
        return HTTPException(
            status.HTTP_409_CONFLICT, "client_query_id already used in another session"
        )
    raise exc


@router.post("/sessions/{session_id}/queries", response_model=SendResult)
def send_query(
    session_id: uuid.UUID, payload: QueryCreate, scope: CurrentMember, pipeline: Pipeline
) -> SendResult:
    """Ask a question. Idempotent on client_query_id: re-sending the same id
    returns the delivered reply, or re-runs the question if the last attempt
    failed."""
    try:
        return pipeline.send(scope.db, scope.member, session_id, payload)
    except (SessionNotFound, QueryInFlight, QuerySessionMismatch) as exc:
        raise _send_errors(exc) from exc


@router.post("/queries/{query_id}/retry", response_model=SendResult)
def retry_query(query_id: uuid.UUID, scope: CurrentMember, pipeline: Pipeline) -> SendResult:
    try:
        return pipeline.retry(scope.db, scope.member, query_id)
    except (SessionNotFound, QueryInFlight, QuerySessionMismatch) as exc:
        raise _send_errors(exc) from exc
