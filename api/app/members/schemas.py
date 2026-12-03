from datetime import date

from pydantic import BaseModel

from app.core.schemas import ORMModel


class PhysicianOut(ORMModel):
    id: str
    display_name: str
    specialisation: str | None = None


class MemberSummary(BaseModel):
    """Member switcher entry (demo stand-in for login)."""

    id: str
    first_name: str
    last_name: str


class MemberProfile(BaseModel):
    id: str
    first_name: str
    last_name: str
    city: str | None
    gender: str | None
    age_years: int | None
    program_start: date
    physician: PhysicianOut
