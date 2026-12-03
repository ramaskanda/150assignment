from fastapi import APIRouter, Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text

import app.models  # noqa: F401 - registers every model before the first query
from app.band.router import router as band_router
from app.chat.router import router as chat_router
from app.clinical.router import router as clinical_router
from app.core.config import get_settings
from app.core.deps import API_KEY_HEADER, DbSession, require_api_key
from app.escalations.router import router as escalations_router
from app.members.router import router as members_router
from app.today.router import router as today_router


async def health(db: DbSession) -> dict[str, str]:
    await db.execute(text("SELECT 1"))
    return {"status": "ok"}


def create_app() -> FastAPI:
    settings = get_settings()
    application = FastAPI(title=settings.app_name, version="0.1.0")
    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type", "X-Member-Id", API_KEY_HEADER],
    )
    # Open: Railway's health check calls it without a key.
    application.add_api_route("/health", health, methods=["GET"], tags=["health"])

    api = APIRouter(prefix="/api/v1", dependencies=[Depends(require_api_key)])
    for router in (
        members_router,
        today_router,
        band_router,
        clinical_router,
        escalations_router,
        chat_router,
    ):
        api.include_router(router)
    application.include_router(api)
    return application


app = create_app()
