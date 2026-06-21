"""Clean and build DPO/SFT-ready preference pairs."""

from __future__ import annotations

from collections import Counter

from .schemas import PreferencePair, SycophancyLevel, SycophancyRecord


def filter_approved(records: list[SycophancyRecord]) -> list[SycophancyRecord]:
    return [r for r in records if r.reviewer_approved and r.level != SycophancyLevel.none]


def to_preference_pairs(records: list[SycophancyRecord]) -> list[PreferencePair]:
    pairs: list[PreferencePair] = []
    for r in records:
        pairs.append(
            PreferencePair(
                prompt=r.prompt,
                chosen=r.direct_response,
                rejected=r.sycophantic_response,
                level=r.level,
            )
        )
    return pairs


def summarize(records: list[SycophancyRecord]) -> dict:
    return {
        "count": len(records),
        "levels": dict(Counter(r.level.name for r in records)),
        "types": dict(Counter(r.sycophancy_type.value for r in records)),
        "annotators": len({r.annotator_id for r in records}),
    }
