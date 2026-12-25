"""Smoke tests for the Ozon ABSA + Topic Modeling pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ASPECTS, SENTIMENT_CLASSES, aspect_col
from src.labeling import parse_llm_absa_response
from src.metrics import evaluate_absa_predictions
from src.models_baseline import TfidfBaselineABSA
from src.preprocessing import combine_ozon_fields, prepare_reviews_dataframe
from src.topic_modeling import TopicExplorer


def run_smoke_tests() -> None:
    # 1. Config sanity
    assert len(ASPECTS) == 7
    assert len(SENTIMENT_CLASSES) == 4

    # 2. Preprocessing & field combination
    combined = combine_ozon_fields(
        comment="В целом доволен.",
        pros="Быстрая доставка",
        cons="Мятая коробка",
    )
    assert "[Достоинства] Быстрая доставка" in combined
    assert "[Недостатки] Мятая коробка" in combined
    assert "[Комментарий] В целом доволен." in combined

    # 3. LLM JSON parser robustness
    raw_llm = """```json
    {"quality": "positive", "delivery": "NEGATIVE", "packaging": "invalid_val"}
    ```"""
    parsed = parse_llm_absa_response(raw_llm)
    assert parsed["quality"] == "positive"
    assert parsed["delivery"] == "negative"
    assert parsed["packaging"] == "not_mentioned"
    assert parsed["service"] == "not_mentioned"

    # 4. End-to-end synthetic train -> predict -> evaluate -> topic modeling
    from scripts.generate_demo_data import generate_dataset

    df = generate_dataset(n_reviews=120, seed=7)
    clean_df = prepare_reviews_dataframe(df, text_col="text")
    assert len(clean_df) > 50

    train_df = clean_df.iloc[:90].reset_index(drop=True)
    test_df = clean_df.iloc[90:].reset_index(drop=True)

    model = TfidfBaselineABSA().fit(train_df)
    preds = model.predict(test_df["text"].tolist())
    assert list(preds.columns) == [aspect_col(a) for a in ASPECTS]

    metrics = evaluate_absa_predictions(test_df, preds)
    assert 0.0 <= metrics["summary"]["overall_macro_f1"] <= 1.0

    explorer = TopicExplorer(prefer_bertopic=False, n_fallback_topics=4)
    topic_res = explorer.fit_transform(clean_df["text"].tolist())
    assert len(topic_res.topics) == len(clean_df)
    assert not topic_res.topic_info.empty

    print("ALL SMOKE TESTS PASSED!")
    print("Smoke baseline metrics:", metrics["summary"])


if __name__ == "__main__":
    run_smoke_tests()
