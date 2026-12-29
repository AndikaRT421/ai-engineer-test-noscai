from typing import Literal

from pydantic import BaseModel, ConfigDict


class Medication(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    name: str
    dose: str | None
    status: Literal["active", "stopped", "prescribed", "uncertain"]


class Extraction(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    symptoms: list[str]
    medications: list[Medication]
    allergies_or_warnings: list[str]
    follow_up_actions: list[str]
    uncertainty_flags: list[str]
