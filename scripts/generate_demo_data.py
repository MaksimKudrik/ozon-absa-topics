"""Generate a realistic Ozon marketplace demo dataset & train the baseline model.

Use this script to immediately test the full pipeline and Streamlit dashboard
before running large-scale Silver labeling and RuBERT fine-tuning in Google Colab.
"""

from __future__ import annotations

import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ASPECTS, MODELS_DIR, PROCESSED_DATA_DIR, aspect_col
from src.metrics import evaluate_absa_predictions
from src.models_baseline import TfidfBaselineABSA
from src.preprocessing import combine_ozon_fields


CATEGORIES = [
    "Электроника",
    "Одежда и обувь",
    "Дом и кухня",
    "Красота и уход",
    "Детские товары",
]

# Aspect-conditioned Russian review fragments modeled after real Ozon reviews
ASPECT_SNIPPETS: dict[str, dict[str, list[str]]] = {
    "quality": {
        "positive": [
            "Качество отличное, материалы плотные и добротные.",
            "Сделано очень аккуратно, ничего не люфтит, швы ровные.",
            "Товар качественный, пользуюсь уже месяц — как новый.",
            "Пластик крепкий, без запаха, сборка на высоте.",
        ],
        "negative": [
            "Пришёл с явным браком, сломался на второй день.",
            "Качество ужасное, дешёвый хлипкий пластик и торчат нитки.",
            "Через неделю перестал работать, треснул корпус.",
            "Очень низкое качество материалов, быстро облезла краска.",
        ],
        "neutral": [
            "Качество среднее, без восторга, на сезон хватит.",
            "По материалам обычно, есть мелкие недочёты, но терпимо.",
        ],
    },
    "delivery": {
        "positive": [
            "Доставили быстро, даже на день раньше срока в пункт выдачи Ozon.",
            "Доставка молниеносная, курьер привёз точно ко времени.",
            "Пришло за два дня без задержек.",
        ],
        "negative": [
            "Доставку переносили три раза, ждал почти две недели.",
            "Очень долгая доставка, заказ застрял на сортировке.",
            "Курьер опоздал на весь день и не позвонил заранее.",
        ],
        "neutral": [
            "Доставка шла стандартно по срокам, около пяти дней.",
        ],
    },
    "packaging": {
        "positive": [
            "Упаковано на совесть в пупырку и плотную коробку, всё целое.",
            "Комплектация полная, заводская пломба на месте, можно на подарок.",
            "Отличная защитная упаковка, ничего не пролилось и не помялось.",
        ],
        "negative": [
            "Коробка пришла вся мятая и рваная, на подарок уже не годится.",
            "Упаковали просто в тонкий пакет, в итоге внутри всё побилось.",
            "Недокомплект — не положили кабель и инструкцию.",
        ],
        "neutral": [
            "Коробка чуть помялась по углам, но сам товар не пострадал.",
        ],
    },
    "price": {
        "positive": [
            "За такую цену по акции просто подарок, дешевле чем в магазинах.",
            "Отличное соотношение цены и качества, брал со скидкой Ozon Карты.",
            "Цена полностью оправдана, стоит каждого рубля.",
        ],
        "negative": [
            "Цена сильно завышена, своих денег точно не стоит.",
            "Очень дорого для такого простого товара, пожалел о покупке.",
            "После покупки цена резко упала, переплатил зря.",
        ],
        "neutral": [
            "Цена средняя по рынку, не дёшево и не дорого.",
        ],
    },
    "description_match": {
        "positive": [
            "Полностью соответствует описанию и фото в карточке.",
            "Размер подошёл идеально, цвет вживую точно такой же.",
            "Все заявленные характеристики совпадают на сто процентов.",
        ],
        "negative": [
            "Не соответствует описанию: прислали другой цвет и размер маломерит.",
            "На фото выглядит гораздо лучше, реальные характеристики завышены.",
            "Мощность в реальности вдвое ниже, чем указано в карточке товара.",
        ],
        "neutral": [
            "Оттенок немного темнее чем на фото, но в целом похоже.",
        ],
    },
    "usability": {
        "positive": [
            "Очень удобный в использовании, сразу разобрался без инструкции.",
            "Работает тихо и эффективно, функции выполняет на ура.",
            "Лёгкий, эргономичный, пользоваться одно удовольствие.",
        ],
        "negative": [
            "Неудобно пользоваться, постоянно зависает и шумит.",
            "Со своей задачей почти не справляется, неудобная конструкция.",
            "Сложное управление и короткий шнур, мучение а не работа.",
        ],
        "neutral": [
            "Пользоваться можно, но нужно привыкнуть к кнопкам.",
        ],
    },
    "service": {
        "positive": [
            "Продавец быстро ответил в чате и помог с выбором.",
            "Без проблем оформили обмен, поддержка сработала оперативно.",
        ],
        "negative": [
            "Продавец игнорирует сообщения в чате, в возврате брака отказали.",
            "Поддержка отвечает шаблонами, возврат денег тянут уже неделю.",
            "Хамское отношение продавца, заявку на возврат отклонили без причины.",
        ],
        "neutral": [
            "Возврат оформили через ПВЗ, но пришлось подождать подтверждение.",
        ],
    },
}


def generate_dataset(n_reviews: int = 800, seed: int = 42) -> pd.DataFrame:
    rng = random.Random(seed)
    base_date = datetime(2026, 8, 1)
    rows = []

    for idx in range(n_reviews):
        category = rng.choice(CATEGORIES)
        # Balanced rating distribution so all sentiment polarities are well represented
        rating = rng.choices([1, 2, 3, 4, 5], weights=[0.18, 0.14, 0.18, 0.20, 0.30], k=1)[0]

        n_aspects = rng.choices([1, 2, 3, 4], weights=[0.15, 0.40, 0.32, 0.13], k=1)[0]
        chosen_aspects = rng.sample(ASPECTS, k=n_aspects)

        labels = {aspect_col(a): "not_mentioned" for a in ASPECTS}
        pros_parts: list[str] = []
        cons_parts: list[str] = []
        comment_parts: list[str] = []

        for aspect in chosen_aspects:
            if rating >= 5:
                sentiment = rng.choices(["positive", "neutral", "negative"], weights=[0.84, 0.10, 0.06], k=1)[0]
            elif rating == 4:
                sentiment = rng.choices(["positive", "neutral", "negative"], weights=[0.58, 0.20, 0.22], k=1)[0]
            elif rating == 3:
                sentiment = rng.choices(["positive", "neutral", "negative"], weights=[0.30, 0.25, 0.45], k=1)[0]
            elif rating == 2:
                sentiment = rng.choices(["positive", "neutral", "negative"], weights=[0.14, 0.14, 0.72], k=1)[0]
            else:
                sentiment = rng.choices(["positive", "neutral", "negative"], weights=[0.06, 0.08, 0.86], k=1)[0]

            labels[aspect_col(aspect)] = sentiment
            snippet = rng.choice(ASPECT_SNIPPETS[aspect][sentiment])

            if sentiment == "positive" and rng.random() < 0.65:
                pros_parts.append(snippet)
            elif sentiment == "negative" and rng.random() < 0.65:
                cons_parts.append(snippet)
            else:
                comment_parts.append(snippet)

        pros = " ".join(pros_parts)
        cons = " ".join(cons_parts)
        comment = " ".join(comment_parts)
        text = combine_ozon_fields(comment=comment, pros=pros, cons=cons)

        review_date = (base_date + timedelta(days=rng.randint(0, 140))).strftime("%Y-%m-%d")

        row = {
            "review_id": f"ozon_{idx:05d}",
            "date": review_date,
            "category": category,
            "rating": rating,
            "pros": pros,
            "cons": cons,
            "comment": comment,
            "text": text,
        }
        row.update(labels)
        rows.append(row)

    return pd.DataFrame(rows)


def main() -> None:
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = generate_dataset(n_reviews=900, seed=42)
    demo_path = PROCESSED_DATA_DIR / "ozon_demo_labeled.csv"
    df.to_csv(demo_path, index=False, encoding="utf-8-sig")

    # Train/test split to train and verify baseline model immediately
    train_df = df.iloc[:720].reset_index(drop=True)
    test_df = df.iloc[720:].reset_index(drop=True)

    train_df.to_csv(PROCESSED_DATA_DIR / "demo_train.csv", index=False, encoding="utf-8-sig")
    test_df.to_csv(PROCESSED_DATA_DIR / "demo_test.csv", index=False, encoding="utf-8-sig")

    model = TfidfBaselineABSA()
    model.fit(train_df, text_col="text")
    model_path = model.save(MODELS_DIR / "baseline_tfidf.joblib")

    preds = model.predict(test_df["text"].tolist())
    metrics = evaluate_absa_predictions(test_df, preds)

    print(f"Saved demo dataset: {demo_path} ({len(df)} reviews)")
    print(f"Saved baseline model: {model_path}")
    print("Demo test metrics:", metrics["summary"])


if __name__ == "__main__":
    main()
