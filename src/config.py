"""Stage 1: Central configuration — aspects taxonomy, sentiment classes, and dataset ID."""

DATASET_ID = "Hplss/wb-review-dataset"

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

# 4 unified classes per aspect
SENTIMENT_CLASSES: list[str] = [
    "not_mentioned",
    "negative",
    "neutral",
    "positive",
]

SENTIMENT_TO_ID: dict[str, int] = {label: i for i, label in enumerate(SENTIMENT_CLASSES)}
ID_TO_SENTIMENT: dict[int, str] = {i: label for i, label in enumerate(SENTIMENT_CLASSES)}


def aspect_col(aspect: str) -> str:
    return f"aspect_{aspect}"


ASPECT_COLUMNS: list[str] = [aspect_col(a) for a in ASPECTS]
