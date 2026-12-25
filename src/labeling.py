"""LLM prompt templates, JSON parsing/validation, and Gold-set template builder."""

from __future__ import annotations

import json
import re
from typing import Any

import pandas as pd

from src.config import (
    ASPECTS,
    ASPECT_DESCRIPTIONS_RU,
    ASPECT_LABELS_RU,
    SENTIMENT_CLASSES,
    aspect_col,
)


SYSTEM_PROMPT_ABSA = """Ты эксперт-аннотатор отзывов покупателей российского маркетплейса Ozon.
Твоя задача — выполнить аспектный анализ тональности (ABSA) отзыва строго по 7 аспектам.

Аспекты:
- quality: Качество товара (материалы, сборка, брак, прочность, долговечность)
- delivery: Доставка и сроки (скорость, задержки, перенос даты, курьер, ПВЗ)
- packaging: Упаковка и комплектация (коробка, защитная плёнка, помятость, недокомплект)
- price: Цена и ценность (соотношение цена/качество, дорого, дёшево, скидка)
- description_match: Соответствие описанию (фото, цвет, размер, заявленные характеристики)
- usability: Удобство и функциональность (работает ли как надо, простота, эффективность)
- service: Сервис и продавец (поддержка, возврат, общение с продавцом, гарантия)

Допустимые значения для каждого аспекта:
- "not_mentioned" — аспект НЕ упоминается в отзыве (даже косвенно)
- "positive" — положительная оценка аспекта
- "neutral" — нейтральная или смешанная оценка аспекта
- "negative" — отрицательная оценка аспекта

Правила:
1. Не додумывай аспекты, которых нет в тексте: если доставка не упомянута, ставь "not_mentioned".
2. Если в отзыве есть "[Достоинства]" и "[Недостатки]", учитывай контекст каждой секции.
3. Верни ТОЛЬКО валидный JSON-объект без пояснений и без markdown-обёрток.
"""


def build_user_prompt(review_text: str) -> str:
    """Create the user prompt for a single review."""
    schema_hint = {aspect: "not_mentioned|positive|neutral|negative" for aspect in ASPECTS}
    return (
        f"Отзыв покупателя:\n\"\"\"{review_text}\"\"\"\n\n"
        f"Верни JSON строго в формате:\n{json.dumps(schema_hint, ensure_ascii=False)}"
    )


def parse_llm_absa_response(raw_text: str) -> dict[str, str]:
    """Robustly extract and validate the 7-aspect JSON dictionary from LLM output."""
    cleaned = raw_text.strip()

    # Strip markdown code fences if present
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)

    try:
        parsed: dict[str, Any] = json.loads(cleaned)
    except json.JSONDecodeError:
        return {aspect: "not_mentioned" for aspect in ASPECTS}

    valid_set = set(SENTIMENT_CLASSES)
    normalized: dict[str, str] = {}
    for aspect in ASPECTS:
        val = str(parsed.get(aspect, "not_mentioned")).strip().lower()
        if val not in valid_set:
            val = "not_mentioned"
        normalized[aspect] = val
    return normalized


def export_gold_labeling_template(
    df: pd.DataFrame,
    output_path: str,
    text_col: str = "text",
) -> pd.DataFrame:
    """Create an annotator-friendly CSV/Excel table for manual Gold-set labeling."""
    cols = [c for c in ("review_id", "category", "rating", text_col) if c in df.columns]
    template = df[cols].copy()
    for aspect in ASPECTS:
        template[aspect_col(aspect)] = "not_mentioned"
    template["annotator_note"] = ""

    if str(output_path).endswith(".xlsx"):
        template.to_excel(output_path, index=False)
    else:
        template.to_csv(output_path, index=False, encoding="utf-8-sig")
    return template


def get_annotation_guidelines_markdown() -> str:
    """Return concise Russian annotation guide for the Gold-set."""
    lines = ["# Инструкция разметки Gold-сета (ABSA Ozon)\n"]
    lines.append("Для каждого отзыва проставьте одно из значений: `not_mentioned`, `positive`, `neutral`, `negative`.\n")
    for aspect in ASPECTS:
        lines.append(f"- **{aspect_col(aspect)}** ({ASPECT_LABELS_RU[aspect]}): {ASPECT_DESCRIPTIONS_RU[aspect]}")
    return "\n".join(lines)
