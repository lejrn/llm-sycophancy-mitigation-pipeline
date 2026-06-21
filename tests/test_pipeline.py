import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_full_pipeline(tmp_path):
    out = tmp_path / "artifacts"
    subprocess.check_call(
        [sys.executable, str(ROOT / "scripts" / "run_pipeline.py"), "--out", str(out)],
        cwd=ROOT,
    )
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["preference_pairs"] >= 10
    assert metrics["passed_gate"] is True
