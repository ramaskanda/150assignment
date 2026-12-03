import datetime as dt

from pydantic import BaseModel, ConfigDict


class ORMModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class EvidenceOut(BaseModel):
    label: str
    value: str
    date: dt.date | None = None
    source_ids: list[str] = []
