"""Proxy trainer: classify sycophantic vs direct responses (CI demo)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .schemas import PreferencePair


@dataclass
class TrainResult:
    model_path: Path
    train_size: int


def pairs_to_labeled_texts(pairs: list[PreferencePair]) -> list[tuple[str, int]]:
    rows: list[tuple[str, int]] = []
    for p in pairs:
        rows.append((p.rejected, 1))  # sycophantic
        rows.append((p.chosen, 0))  # preferred direct
    return rows


def train_proxy(pairs: list[PreferencePair], out_dir: Path) -> TrainResult:
    labeled = pairs_to_labeled_texts(pairs)
    texts = [t[0] for t in labeled]
    labels = [t[1] for t in labeled]

    clf: Pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
            ("clf", LogisticRegression(max_iter=300, class_weight="balanced")),
        ]
    )
    clf.fit(texts, labels)

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "sycophancy_proxy.joblib"
    joblib.dump(clf, path)
    return TrainResult(model_path=path, train_size=len(labeled))
