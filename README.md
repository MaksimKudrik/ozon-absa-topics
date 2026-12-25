# Аспектный анализ тональности отзывов интернет-магазина Ozon с выявлением ключевых тем

Проект для конкурса **«Большие вызовы»**: автоматический аспектный анализ тональности (ABSA) русскоязычных отзывов маркетплейса **Ozon** + тематическое моделирование (**BERTopic**) + интерактивный веб-дашборд (**Streamlit + Plotly**).

## Что внутри

- **7 универсальных аспектов Ozon:** `quality` (качество), `delivery` (доставка), `packaging` (упаковка), `price` (цена), `description_match` (соответствие описанию), `usability` (удобство/функциональность), `service` (сервис/продавец).
- **4 класса на каждый аспект:** `not_mentioned`, `negative`, `neutral`, `positive`.
- **Гибридная схема данных:** Silver-авторазметка через LLM (`notebooks/02_llm_silver_labeling.ipynb`) + ручная валидация на Gold-сете.
- **Сравнение 3 подходов:**
  1. **Baseline:** `TF-IDF (word + char n-grams) + LogisticRegression` (`src/models_baseline.py`)
  2. **Fine-tuned RuBERT:** Multi-Head `rubert-tiny2` / `DeepPavlov/rubert-base-cased` (`notebooks/03_baseline_and_rubert_colab.ipynb`)
  3. **Zero-shot LLM:** оценка качества и скорости на том же Gold-тесте (`notebooks/02_llm_silver_labeling.ipynb`)
- **Выявление ключевых тем:** `BERTopic` (`notebooks/04_bertopic_analysis.ipynb` + `src/topic_modeling.py`) с выделением проблемных подтем внутри негативных аспектов и сравнением с LDA.
- **Веб-дашборд:** `app/streamlit_app.py` (4 вкладки: Обзор/KPI, Аспекты × Тональность, Ключевые темы, Проверка одного отзыва и загрузка CSV).

## Быстрый старт (локально)

> Рекомендуемая версия Python для полного ML-стека (`torch`, `bertopic`, `hdbscan`): **Python 3.11 или 3.12**. Обучение RuBERT и BERTopic удобно запускать в **Google Colab (GPU T4)** с помощью `requirements-colab.txt`.

```powershell
# 1. Создать и активировать виртуальное окружение (желательно Python 3.11 / 3.12)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Установить базовые зависимости
pip install -r requirements.txt

# 3. Сгенерировать демонстрационный набор Ozon и обучить baseline-модель
python scripts/generate_demo_data.py

# 4. Запустить интерактивный дашборд
streamlit run app/streamlit_app.py
```

## Порядок проведения экспериментов для защиты

1. `notebooks/01_eda_and_sampling.ipynb` — загрузка датасета отзывов (CSV с Ozon или `ai-forever/ru-reviews-classification` с Hugging Face), очистка, EDA, стратифицированная выборка и выгрузка `gold_to_label.csv`.
2. Ручная разметка 300–500 отзывов Gold-сета (`val_gold.csv` + `test_gold.csv`).
3. `notebooks/02_llm_silver_labeling.ipynb` — авторазметка Silver-сета через LLM (Qwen2.5-7B-Instruct в Colab или OpenAI-compatible API) + замер качества Silver vs Gold и Zero-shot LLM benchmark на `test_gold`.
4. `notebooks/03_baseline_and_rubert_colab.ipynb` — обучение Baseline, дообучение `cointegrated/rubert-tiny2` и `DeepPavlov/rubert-base-cased` на GPU T4, сводная таблица метрик (`Macro-F1`, `Aspect Detection F1`, `Sentiment F1`, `CPU latency ms`) и сохранение модели в `models/rubert_absa/`.
5. `notebooks/04_bertopic_analysis.ipynb` — обучение BERTopic, сравнение с LDA, поиск ключевых подтем внутри негативных аспектов и сохранение графиков в `reports/figures/`.
6. `streamlit run app/streamlit_app.py` — живая демонстрация продукта перед жюри.
