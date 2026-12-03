import datetime as dt

from pydantic import BaseModel


class ReadingOut(BaseModel):
    metric_code: str
    date: dt.date
    value: float
    unit: str
    versions: int
    source_id: str


class BandHistoryOut(BaseModel):
    member_id: str
    as_of: dt.date
    start: dt.date
    end: dt.date
    coverage_start: dt.date | None
    coverage_end: dt.date | None
    readings: list[ReadingOut]
