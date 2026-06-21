#!/usr/bin/env python3
"""Sycophancy mitigation: ingest → pairs → train proxy → eval."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import joblib
from pipeline.clean import filter_approved, summarize, to_preference_pairs
from pipeline.eval import evaluate_proxy
from pipeline.ingest import ingest_directory
from pipeline.train import train_proxy


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "samples")
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts")
    args = parser.parse_args()

    raw = ingest_directory(args.data_dir)
    cleaned = filter_approved(raw)
    pairs = to_preference_pairs(cleaned)

    print("Summary:", json.dumps(summarize(cleaned), indent=2))
    print(f"Preference pairs: {len(pairs)}")

    result = train_proxy(pairs, args.out)
    model = joblib.load(result.model_path)
    metrics = evaluate_proxy(model, pairs)

    out = {
        "train_size": result.train_size,
        "preference_pairs": len(pairs),
        "sycophancy_detection_f1": metrics.sycophancy_detection_f1,
        "estimated_sycophancy_rate": metrics.estimated_sycophancy_rate,
        "passed_gate": metrics.passed_gate,
    }
    (args.out / "metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(metrics.report)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
