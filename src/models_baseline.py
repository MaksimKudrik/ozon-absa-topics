"""Baseline ABSA model: TF-IDF (word + char n-grams) + LogisticRegression per aspect."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

from src.config import ASPECTS, SENTIMENT_CLASSES, aspect_col


class TfidfBaselineABSA:
    """Fast CPU-friendly baseline using word + char TF-IDF and one LogReg head per aspect."""

    def __init__(
        self,
        aspects: list[str] | None = None,
        max_word_features: int = 25000,
        max_char_features: int = 30000,
        c_value: float = 2.0,
    ) -> None:
        self.aspects = aspects or list(ASPECTS)
        self.vectorizer = FeatureUnion(
            [
                (
                    "word",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        max_features=max_word_features,
                        sublinear_tf=True,
                        min_df=2,
                    ),
                ),
                (
                    "char",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        max_features=max_char_features,
                        sublinear_tf=True,
                        min_df=3,
                    ),
                ),
            ]
        )
        self.c_value = c_value
        self.classifiers: dict[str, LogisticRegression] = {}
        self.single_class_fallback: dict[str, str] = {}

    def fit(self, df: pd.DataFrame, text_col: str = "text") -> "TfidfBaselineABSA":
        texts = df[text_col].fillna("").astype(str).tolist()
        x_mat = self.vectorizer.fit_transform(texts)

        self.classifiers = {}
        self.single_class_fallback = {}

        for aspect in self.aspects:
            col = aspect_col(aspect)
            y = df[col].fillna("not_mentioned").astype(str).values
            unique_classes = np.unique(y)
            if len(unique_classes) < 2:
                self.single_class_fallback[aspect] = str(unique_classes[0])
                continue

            clf = LogisticRegression(
                C=self.c_value,
                max_iter=1000,
                class_weight="balanced",
                random_state=42,
            )
            clf.fit(x_mat, y)
            self.classifiers[aspect] = clf

        return self

    def predict(self, texts: list[str]) -> pd.DataFrame:
        x_mat = self.vectorizer.transform([str(t or "") for t in texts])
        preds: dict[str, list[str]] = {}
        for aspect in self.aspects:
            col = aspect_col(aspect)
            if aspect in self.single_class_fallback:
                preds[col] = [self.single_class_fallback[aspect]] * len(texts)
            else:
                preds[col] = self.classifiers[aspect].predict(x_mat).tolist()
        return pd.DataFrame(preds)

    def predict_one_with_scores(self, text: str) -> dict[str, dict[str, Any]]:
        """Return predicted sentiment and confidence per aspect for a single review."""
        x_mat = self.vectorizer.transform([str(text or "")])
        result: dict[str, dict[str, Any]] = {}
        for aspect in self.aspects:
            if aspect in self.single_class_fallback:
                label = self.single_class_fallback[aspect]
                result[aspect] = {"sentiment": label, "confidence": 1.0, "probs": {label: 1.0}}
                continue

            clf = self.classifiers[aspect]
            probs = clf.predict_proba(x_mat)[0]
            classes = clf.classes_.tolist()
            best_idx = int(np.argmax(probs))
            prob_map = {cls: float(p) for cls, p in zip(classes, probs)}
            for cls in SENTIMENT_CLASSES:
                prob_map.setdefault(cls, 0.0)
            result[aspect] = {
                "sentiment": classes[best_idx],
                "confidence": float(probs[best_idx]),
                "probs": prob_map,
            }
        return result

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, target)
        return target

    @classmethod
    def load(cls, path: str | Path) -> "TfidfBaselineABSA":
        return joblib.load(path)
