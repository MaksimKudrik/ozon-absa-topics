"""Unified ABSA evaluation metrics: Macro-F1, Aspect Detection F1, Sentiment F1, and comparison tables."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score

from src.config import ASPECTS, ASPECT_LABELS_RU, SENTIMENT_CLASSES, aspect_col


def evaluate_absa_predictions(
    y_true_df: pd.DataFrame,
    y_pred_df: pd.DataFrame,
    aspects: list[str] | None = None,
) -> dict[str, Any]:
    """Compute per-aspect and overall ABSA metrics.

    Metrics:
    - overall_macro_f1: mean of 4-class Macro-F1 across all aspects
    - overall_micro_f1: micro-F1 over flattened (review x aspect) predictions
    - aspect_detection_f1: binary F1 for whether an aspect is mentioned (!= not_mentioned)
    - sentiment_on_mentioned_f1: 3-class Macro-F1 on pairs where ground truth aspect is mentioned
    """
    target_aspects = aspects or ASPECTS
    per_aspect_rows: list[dict[str, Any]] = []

    all_true: list[str] = []
    all_pred: list[str] = []
    det_true: list[int] = []
    det_pred: list[int] = []
    sent_true: list[str] = []
    sent_pred: list[str] = []

    for aspect in target_aspects:
        col = aspect_col(aspect)
        yt = y_true_df[col].astype(str).tolist()
        yp = y_pred_df[col].astype(str).tolist()

        all_true.extend(yt)
        all_pred.extend(yp)

        dt = [0 if v == "not_mentioned" else 1 for v in yt]
        dp = [0 if v == "not_mentioned" else 1 for v in yp]
        det_true.extend(dt)
        det_pred.extend(dp)

        macro_f1 = f1_score(yt, yp, labels=SENTIMENT_CLASSES, average="macro", zero_division=0)
        det_f1 = f1_score(dt, dp, average="binary", zero_division=0)
        det_prec = precision_score(dt, dp, average="binary", zero_division=0)
        det_rec = recall_score(dt, dp, average="binary", zero_division=0)

        # Conditional sentiment F1 where ground truth aspect is mentioned
        m_yt = [t for t, _ in zip(yt, yp) if t != "not_mentioned"]
        m_yp = [p for t, p in zip(yt, yp) if t != "not_mentioned"]
        sent_true.extend(m_yt)
        sent_pred.extend(m_yp)
        cond_sent_f1 = (
            f1_score(
                m_yt,
                m_yp,
                labels=["negative", "neutral", "positive"],
                average="macro",
                zero_division=0,
            )
            if m_yt
            else 0.0
        )

        per_aspect_rows.append(
            {
                "aspect": aspect,
                "aspect_ru": ASPECT_LABELS_RU.get(aspect, aspect),
                "support_mentioned": int(sum(dt)),
                "macro_f1_4cls": round(float(macro_f1), 4),
                "detection_f1": round(float(det_f1), 4),
                "detection_precision": round(float(det_prec), 4),
                "detection_recall": round(float(det_rec), 4),
                "sentiment_f1_mentioned": round(float(cond_sent_f1), 4),
            }
        )

    per_aspect_df = pd.DataFrame(per_aspect_rows)
    overall_macro_f1 = float(per_aspect_df["macro_f1_4cls"].mean())
    overall_micro_f1 = float(f1_score(all_true, all_pred, average="micro", zero_division=0))
    overall_det_f1 = float(f1_score(det_true, det_pred, average="binary", zero_division=0))
    overall_sent_f1 = (
        float(
            f1_score(
                sent_true,
                sent_pred,
                labels=["negative", "neutral", "positive"],
                average="macro",
                zero_division=0,
            )
        )
        if sent_true
        else 0.0
    )

    return {
        "summary": {
            "overall_macro_f1": round(overall_macro_f1, 4),
            "overall_micro_f1": round(overall_micro_f1, 4),
            "aspect_detection_f1": round(overall_det_f1, 4),
            "sentiment_on_mentioned_f1": round(overall_sent_f1, 4),
        },
        "per_aspect": per_aspect_df,
        "flat_report": classification_report(
            all_true, all_pred, labels=SENTIMENT_CLASSES, zero_division=0, output_dict=True
        ),
    }


def build_model_comparison_table(results_by_model: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Build a presentation-ready comparison DataFrame across models."""
    rows: list[dict[str, Any]] = []
    for model_name, payload in results_by_model.items():
        summary = payload.get("summary", payload)
        row = {"model": model_name}
        row.update(summary)
        if "latency_ms_cpu" in payload:
            row["latency_ms_cpu"] = round(float(payload["latency_ms_cpu"]), 2)
        rows.append(row)
    return pd.DataFrame(rows)
