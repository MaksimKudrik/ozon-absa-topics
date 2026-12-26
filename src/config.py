"""Step 1: Central project configuration — aspects, sentiment classes, and dataset settings."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Dataset source (mirrored on both Kaggle and Hugging Face)
HF_DATASET_ID = "Hplss/wb-review-dataset"

# 7 universal marketplace aspects
ASPECTS: list[str] = [
    "quality",
    "delivery",
    "packaging",
    "price",
    "description_match",
    "usability",
    "service",
]

ASPECT_LABELS_RU: dict[str, str] = {
    "quality": "Качество товара",
    "delivery": "Доставка и сроки",
    "packaging": "Упаковка и комплектация",
    "price": "Цена и ценность",
    "description_match": "Соответствие описанию",
    "usability": "Удобство и функциональность",
    "service": "Сервис и продавец",
}

ASPECT_DESCRIPTIONS_RU: dict[str, str] = {
    "quality": "Материалы, сборка, брак, прочность, срок службы",
    "delivery": "Скорость доставки, задержки, ПВЗ, курьер",
    "packaging": "Целостность коробки, защитная упаковка, комплектация",
    "price": "Соотношение цена/качество, скидки, дорого или выгодно",
    "description_match": "Совпадение фото, цвета, размера и характеристик с карточкой",
    "usability": "Удобство использования, эффективность, работа функций",
    "service": "Общение с продавцом, возврат, гарантия, поддержка",
}

# Unified 4-class target per aspect
SENTIMENT_CLASSES: list[str] = [
    "not_mentioned",
    "negative",
    "neutral",
    "positive",
]

SENTIMENT_TO_ID: dict[str, int] = {label: i for i, label in enumerate(SENTIMENT_CLASSES)}
ID_TO_SENTIMENT: dict[int, str] = {i: label for i, label in enumerate(SENTIMENT_CLASSES)}


def aspect_col(aspect: str) -> str:
    """Column name for an aspect target in CSV tables."""
    return f"aspect_{aspect}"


ASPECT_COLUMNS: list[str] = [aspect_col(a) for a in ASPECTS]
