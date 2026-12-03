from fastapi import APIRouter, HTTPException, status

from app.audit import crud as audit
from app.clinical import crud
from app.clinical.schemas import BiomarkerOut, IntakeOut, ProtocolOut, YouAgeOut
from app.core.deps import AsOf, CurrentMember

router = APIRouter(prefix="/me", tags=["clinical"])


async def _log_read(scope, action: str, detail: dict | None = None) -> None:
    audit.log(
        scope.db,
        actor=f"member:{scope.member.id}",
        member_id=scope.member.id,
        action=action,
        detail=detail,
    )
    await scope.db.commit()


@router.get("/biomarkers", response_model=list[BiomarkerOut])
async def biomarkers(scope: CurrentMember, as_of: AsOf) -> list[BiomarkerOut]:
    rows = await crud.list_biomarkers(scope.db, scope.member.id, measured_on_or_before=as_of)
    await _log_read(scope, "read_biomarkers", {"rows": len(rows)})
    return [BiomarkerOut.model_validate(r) for r in rows]


@router.get("/protocol", response_model=ProtocolOut)
async def protocol(scope: CurrentMember) -> ProtocolOut:
    row = await crud.get_active_protocol(scope.db, scope.member.id)
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No signed protocol")
    await _log_read(scope, "read_protocol", {"protocol_id": row.id})
    return ProtocolOut.model_validate(row)


@router.get("/youage", response_model=YouAgeOut)
async def youage(scope: CurrentMember) -> YouAgeOut:
    row = await crud.latest_youage(scope.db, scope.member.id)
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No YouAge score")
    await _log_read(scope, "read_youage")
    return YouAgeOut.model_validate(row)


@router.get("/intake", response_model=IntakeOut)
async def intake(scope: CurrentMember) -> IntakeOut:
    row = await crud.get_intake(scope.db, scope.member.id)
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No intake answers")
    await _log_read(scope, "read_intake")
    return IntakeOut.model_validate(row)
