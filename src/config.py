"""Central configuration: aspects taxonomy, sentiment labels, paths, and defaults."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# 7 universal e-commerce aspects for Ozon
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
    "delivery": "Скорость доставки, задержки, перенос даты, ПВЗ и курьер",
    "packaging": "Целостность коробки, защитная упаковка, полнота комплектации",
    "price": "Соотношение цена/качество, скидки, завышенная или выгодная стоимость",
    "description_match": "Совпадение фото, цвета, размера и характеристик с реальностью",
    "usability": "Удобство использования, эффективность, функциональность товара",
    "service": "Общение с продавцом, возврат, гарантия, работа поддержки",
}

# 4 classes per aspect (unified ABSA formulation)
SENTIMENT_CLASSES: list[str] = [
    "not_mentioned",
    "negative",
    "neutral",
    "positive",
]

SENTIMENT_TO_ID: dict[str, int] = {label: idx for idx, label in enumerate(SENTIMENT_CLASSES)}
ID_TO_SENTIMENT: dict[int, str] = {idx: label for idx, label in enumerate(SENTIMENT_CLASSES)}

SENTIMENT_LABELS_RU: dict[str, str] = {
    "not_mentioned": "Не упомянут",
    "negative": "Негатив",
    "neutral": "Нейтрально",
    "positive": "Позитив",
}

SENTIMENT_COLORS: dict[str, str] = {
    "positive": "#2E9E5B",
    "neutral": "#8C96A5",
    "negative": "#E04F5F",
    "not_mentioned": "#DCE1E8",
}

# Recommended pretrained backbones
DEFAULT_RUBERT_FAST = "cointegrated/rubert-tiny2"
DEFAULT_RUBERT_BASE = "DeepPavlov/rubert-base-cased"
DEFAULT_EMBEDDING_MODEL = "intfloat/multilingual-e5-small"

# Column naming convention for aspect targets
def aspect_col(aspect: str) -> str:
    return f"aspect_{aspect}"


ASPECT_COLUMNS: list[str] = [aspect_col(a) for a in ASPECTS]

# Minimal Russian stopwords for TF-IDF / BERTopic c-TF-IDF
RUSSIAN_STOPWORDS: list[str] = [
    "и", "в", "во", "не", "что", "он", "на", "я", "с", "со", "как", "а", "то",
    "все", "она", "так", "его", "но", "да", "ты", "к", "у", "же", "вы", "за",
    "бы", "по", "только", "ее", "мне", "было", "вот", "от", "меня", "еще", "нет",
    "о", "из", "ему", "теперь", "когда", "даже", "ну", "вдруг", "ли", "если",
    "уже", "или", "ни", "быть", "был", "него", "до", "вас", "нибудь", "опять",
    "уж", "вам", "ведь", "там", "потом", "себя", "ничего", "ей", "может", "они",
    "тут", "где", "есть", "надо", "ней", "для", "мы", "тебя", "их", "чем", "была",
    "сам", "чтоб", "без", "будто", "чего", "раз", "тоже", "себе", "под", "будет",
    "ж", "тогда", "кто", "этот", "того", "потому", "этого", "какой", "совсем",
    "ним", "здесь", "этом", "один", "почти", "мой", "тем", "чтобы", "нее", "сейчас",
    "были", "куда", "зачем", "всех", "никогда", "можно", "при", "наконец", "два",
    "об", "другой", "хоть", "после", "над", "больше", "tot", "через", "эти", "нас",
    "про", "всего", "них", "какая", "много", "разве", "три", "эту", "моя", "впрочем",
    "хорошо", "свою", "этой", "перед", "иногда", "лучше", "чуть", "том", "нельзя",
    "такой", "им", "более", "всегда", "конечно", "всю", "между", "это", "очень",
    "просто", "товар", "заказ", "ozon", "озон", "достоинства", "недостатки", "комментарий",
]
