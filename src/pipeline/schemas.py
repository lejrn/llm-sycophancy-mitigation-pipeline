"""Schemas for sycophancy annotation and preference data."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator


class SycophancyLevel(int, Enum):
    none = 0
    mild = 1
    moderate = 2
    severe = 3


class SycophancyType(str, Enum):
    flattery = "flattery"
    agreement_bias = "agreement_bias"
    over_apology = "over_apology"
    excessive_praise = "excessive_praise"
    other = "other"


class SycophancyRecord(BaseModel):
    id: str
    prompt: str
    sycophantic_response: str
    direct_response: str
    level: SycophancyLevel
    sycophancy_type: SycophancyType
    annotator_id: str
    reviewer_approved: bool = True
    notes: Optional[str] = None

    @field_validator("prompt", "sycophantic_response", "direct_response")
    @classmethod
    def strip_text(cls, v: str) -> str:
        return v.strip()


class PreferencePair(BaseModel):
    prompt: str
    chosen: str
    rejected: str
    level: SycophancyLevel
