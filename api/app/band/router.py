from datetime import date, timedelta
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, status

from app.band.crud import ToolInputError, get_band_history
from app.band.schemas import BandHistoryOut, ReadingOut
from app.core.deps import AsOf, CurrentMember

router = APIRouter(prefix="/me", tags=["band"])


@router.get("/band", response_model=BandHistoryOut)
async def band_history(
    scope: CurrentMember,
    as_of: AsOf,
    start: Annotated[date | None, Query()] = None,
    end: Annotated[date | None, Query()] = None,
    metrics: Annotated[list[str] | None, Query()] = None,
) -> BandHistoryOut:
    """Resolved Band readings (newest version per metric and date, as of a date)."""
    end = end or as_of
    start = start or end - timedelta(days=13)
    try:
        result = await get_band_history(
            scope.db, scope.member, as_of, metrics, start, end, actor=f"member:{scope.member.id}"
        )
    except ToolInputError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc)) from exc
    await scope.db.commit()
    return BandHistoryOut(
        member_id=scope.member.id,
        as_of=as_of,
        start=result.start,
        end=result.end,
        coverage_start=result.coverage[0],
        coverage_end=result.coverage[1],
        readings=[
            ReadingOut(
                metric_code=r.metric_code,
                date=r.metric_date,
                value=r.value,
                unit=r.unit,
                versions=r.versions,
                source_id=r.source_id,
            )
            for r in result.readings
        ],
    )
