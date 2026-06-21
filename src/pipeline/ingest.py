"""Ingest sycophancy annotation exports."""

from __future__ import annotations

import json
from pathlib import Path

from .schemas import SycophancyRecord


def ingest_directory(data_dir: Path) -> list[SycophancyRecord]:
    records: list[SycophancyRecord] = []
    for path in sorted(data_dir.glob("*.jsonl")):
        with path.open(encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                    records.append(SycophancyRecord.model_validate(row))
                except Exception as exc:
                    raise ValueError(f"{path}:{line_no}: {exc}") from exc
    return records
