"""Interactive Streamlit dashboard for Ozon ABSA + BERTopic analytics."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    ASPECTS,
    ASPECT_DESCRIPTIONS_RU,
    ASPECT_LABELS_RU,
    PROCESSED_DATA_DIR,
    SENTIMENT_COLORS,
    SENTIMENT_LABELS_RU,
    aspect_col,
)
from src.inference import ABSAPipeline
from src.preprocessing import combine_ozon_fields, prepare_reviews_dataframe
from src.topic_modeling import TopicExplorer


st.set_page_config(
    page_title="Ozon ABSA & Topic Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle clean styling for aspect cards and KPI metrics
st.markdown(
    """
    <style>
    .aspect-card {
        border-radius: 10px;
        padding: 12px 14px;
        margin-bottom: 10px;
        border-left: 5px solid #8C96A5;
        background-color: rgba(140, 150, 165, 0.08);
    }
    .aspect-title {
        font-weight: 600;
        font-size: 0.95rem;
        margin-bottom: 4px;
    }
    .aspect-meta {
        font-size: 0.85rem;
        opacity: 0.85;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_absa_pipeline() -> ABSAPipeline:
    return ABSAPipeline()


@st.cache_data
def load_dataset(path_str: str) -> pd.DataFrame:
    return pd.read_csv(path_str)


@st.cache_resource
def fit_topics_cached(texts_tuple: tuple[str, ...], prefer_bertopic: bool, n_topics: int):
    explorer = TopicExplorer(
        prefer_bertopic=prefer_bertopic,
        min_topic_size=max(5, len(texts_tuple) // 40),
        n_fallback_topics=n_topics,
    )
    res = explorer.fit_transform(list(texts_tuple))
    return explorer, res


def compute_aspect_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for aspect in ASPECTS:
        col = aspect_col(aspect)
        if col not in df.columns:
            continue
        counts = df[col].value_counts()
        pos = int(counts.get("positive", 0))
        neu = int(counts.get("neutral", 0))
        neg = int(counts.get("negative", 0))
        mentioned = pos + neu + neg
        neg_share = (neg / mentioned * 100.0) if mentioned > 0 else 0.0
        pos_share = (pos / mentioned * 100.0) if mentioned > 0 else 0.0
        rows.append(
            {
                "aspect": aspect,
                "Аспект": ASPECT_LABELS_RU[aspect],
                "Позитив": pos,
                "Нейтрально": neu,
                "Негатив": neg,
                "Упоминаний": mentioned,
                "Доля негатива (%)": round(neg_share, 1),
                "Доля позитива (%)": round(pos_share, 1),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    st.title("Аспектный анализ тональности отзывов Ozon и выявление ключевых тем")
    st.caption(
        "Проект для конкурса «Большие вызовы» · ABSA (7 аспектов × 4 класса) + тематическое моделирование (BERTopic)"
    )

    pipeline = load_absa_pipeline()

    # Sidebar: dataset & model status + filters
    with st.sidebar:
        st.header("Настройки и фильтры")

        if pipeline.backend == "rubert_finetuned":
            st.success("Модель ABSA: **Fine-tuned RuBERT**")
        elif pipeline.backend == "tfidf_baseline":
            st.info("Модель ABSA: **Baseline TF-IDF + LogReg**")
        else:
            st.warning(
                "Модель ABSA не найдена в `models/`. Запустите `python scripts/generate_demo_data.py`."
            )

        available_datasets = sorted(PROCESSED_DATA_DIR.glob("*.csv")) if PROCESSED_DATA_DIR.exists() else []
        if not available_datasets:
            st.error("Нет датасетов в `data/processed/`. Запустите `python scripts/generate_demo_data.py`.")
            st.stop()

        default_idx = 0
        for idx, p in enumerate(available_datasets):
            if p.name in {"silver_train.csv", "ozon_demo_labeled.csv"}:
                default_idx = idx
                break

        selected_file = st.selectbox(
            "Датасет для аналитики",
            options=available_datasets,
            index=default_idx,
            format_func=lambda p: p.name,
        )

        df = load_dataset(str(selected_file))

        if "category" in df.columns:
            all_cats = sorted(df["category"].dropna().unique().tolist())
            selected_cats = st.multiselect("Категории товаров", options=all_cats, default=all_cats)
            df = df[df["category"].isin(selected_cats)]

        if "rating" in df.columns:
            min_r, max_r = int(df["rating"].min()), int(df["rating"].max())
            if min_r < max_r:
                r_low, r_high = st.slider("Оценка (звёзды)", min_r, max_r, (min_r, max_r))
                df = df[(df["rating"] >= r_low) & (df["rating"] <= r_high)]

        st.divider()
        prefer_bertopic = st.checkbox(
            "Использовать BERTopic (если установлен)",
            value=False,
            help="Если BERTopic не установлен локально или нужен мгновенный отклик на CPU, автоматически работает TF-IDF + KMeans.",
        )
        n_fallback_topics = st.slider("Число тем (для быстрого режима)", 4, 12, 7)

    df = df.reset_index(drop=True)
    if df.empty:
        st.warning("По выбранным фильтрам нет отзывов. Измените фильтры в боковой панели.")
        st.stop()

    aspect_summary = compute_aspect_summary(df)

    tab_overview, tab_aspects, tab_topics, tab_live = st.tabs(
        [
            "📈 Обзор и KPI",
            "🎯 Аспекты и тональность",
            "🧩 Ключевые темы (BERTopic)",
            "🔎 Проверка отзыва и CSV",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: Overview & KPIs
    # ------------------------------------------------------------------
    with tab_overview:
        total_reviews = len(df)
        avg_rating = df["rating"].mean() if "rating" in df.columns else float("nan")

        aspect_cols_present = [aspect_col(a) for a in ASPECTS if aspect_col(a) in df.columns]
        has_neg_mask = (
            (df[aspect_cols_present] == "negative").any(axis=1)
            if aspect_cols_present
            else pd.Series([False] * total_reviews)
        )
        neg_review_share = has_neg_mask.mean() * 100.0

        worst_aspect_name = "—"
        worst_aspect_pct = 0.0
        if not aspect_summary.empty and aspect_summary["Упоминаний"].sum() > 0:
            worst_row = aspect_summary.sort_values("Доля негатива (%)", ascending=False).iloc[0]
            worst_aspect_name = str(worst_row["Аспект"])
            worst_aspect_pct = float(worst_row["Доля негатива (%)"])

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Всего отзывов", f"{total_reviews:,}")
        c2.metric("Средний рейтинг", f"{avg_rating:.2f} ★" if pd.notna(avg_rating) else "—")
        c3.metric("Отзывы с негативом по аспектам", f"{neg_review_share:.1f}%")
        c4.metric("Самый проблемный аспект", worst_aspect_name, delta=f"-{worst_aspect_pct:.1f}% негатива", delta_color="inverse")

        col_left, col_right = st.columns([1.2, 1.0])

        with col_left:
            if not aspect_summary.empty:
                melted = aspect_summary.melt(
                    id_vars=["Аспект"],
                    value_vars=["Позитив", "Нейтрально", "Негатив"],
                    var_name="Тональность",
                    value_name="Количество",
                )
                fig_bar = px.bar(
                    melted,
                    y="Аспект",
                    x="Количество",
                    color="Тональность",
                    orientation="h",
                    barmode="stack",
                    color_discrete_map={
                        "Позитив": SENTIMENT_COLORS["positive"],
                        "Нейтрально": SENTIMENT_COLORS["neutral"],
                        "Негатив": SENTIMENT_COLORS["negative"],
                    },
                    title="Распределение тональности по аспектам",
                    height=400,
                )
                fig_bar.update_layout(yaxis={"categoryorder": "total ascending"})
                st.plotly_chart(fig_bar, use_container_width=True)

        with col_right:
            if "rating" in df.columns:
                rating_counts = df["rating"].value_counts().sort_index().reset_index()
                rating_counts.columns = ["Оценка", "Отзывы"]
                fig_rat = px.bar(
                    rating_counts,
                    x="Оценка",
                    y="Отзывы",
                    text="Отзывы",
                    title="Распределение оценок (звёзд)",
                    color="Оценка",
                    color_continuous_scale=["#E04F5F", "#F2A93B", "#2E9E5B"],
                    height=400,
                )
                fig_rat.update_layout(coloraxis_showscale=False)
                st.plotly_chart(fig_rat, use_container_width=True)

        if "date" in df.columns and aspect_cols_present:
            trend_df = df.copy()
            trend_df["month"] = pd.to_datetime(trend_df["date"], errors="coerce").dt.to_period("M").astype(str)
            trend_df["has_negative"] = has_neg_mask.astype(int)
            monthly = (
                trend_df.dropna(subset=["month"])
                .groupby("month", as_index=False)
                .agg(Отзывы=("review_id", "count"), Доля_негатива=("has_negative", lambda s: round(s.mean() * 100, 1)))
            )
            if len(monthly) > 1:
                fig_trend = px.line(
                    monthly,
                    x="month",
                    y="Доля_негатива",
                    markers=True,
                    title="Динамика доли отзывов с негативными аспектами по месяцам (%)",
                    labels={"month": "Месяц", "Доля_негатива": "Доля негатива (%)"},
                )
                st.plotly_chart(fig_trend, use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 2: Aspects & Sentiment Matrix
    # ------------------------------------------------------------------
    with tab_aspects:
        st.subheader("Детальная матрица аспектов")
        if not aspect_summary.empty:
            st.dataframe(
                aspect_summary[
                    ["Аспект", "Упоминаний", "Позитив", "Нейтрально", "Негатив", "Доля позитива (%)", "Доля негатива (%)"]
                ].sort_values("Доля негатива (%)", ascending=False),
                use_container_width=True,
                hide_index=True,
            )

        if "category" in df.columns and aspect_cols_present:
            st.subheader("Тепловая карта: доля негатива (%) по категориям и аспектам")
            heat_rows = []
            for cat, grp in df.groupby("category"):
                row_data = {"Категория": cat}
                for aspect in ASPECTS:
                    col = aspect_col(aspect)
                    if col in grp.columns:
                        mentioned = grp[col] != "not_mentioned"
                        if mentioned.sum() > 0:
                            row_data[ASPECT_LABELS_RU[aspect]] = round(
                                (grp.loc[mentioned, col] == "negative").mean() * 100, 1
                            )
                        else:
                            row_data[ASPECT_LABELS_RU[aspect]] = 0.0
                heat_rows.append(row_data)

            heat_df = pd.DataFrame(heat_rows).set_index("Категория")
            fig_heat = px.imshow(
                heat_df,
                text_auto=True,
                color_continuous_scale="RdYlGn_r",
                aspect="auto",
                labels={"color": "Негатив (%)"},
            )
            st.plotly_chart(fig_heat, use_container_width=True)

        st.subheader("Примеры отзывов по выбранному аспекту")
        fc1, fc2 = st.columns(2)
        chosen_aspect = fc1.selectbox(
            "Аспект",
            options=ASPECTS,
            format_func=lambda a: f"{ASPECT_LABELS_RU[a]} ({a})",
        )
        chosen_sent = fc2.selectbox(
            "Тональность",
            options=["negative", "positive", "neutral"],
            format_func=lambda s: SENTIMENT_LABELS_RU[s],
        )
        col_name = aspect_col(chosen_aspect)
        if col_name in df.columns:
            filtered = df[df[col_name] == chosen_sent]
            st.write(f"Найдено отзывов: **{len(filtered)}**")
            show_cols = [c for c in ("date", "category", "rating", "text") if c in filtered.columns]
            st.dataframe(filtered[show_cols].head(20), use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # TAB 3: Topic Modeling (BERTopic)
    # ------------------------------------------------------------------
    with tab_topics:
        st.subheader("Выявление ключевых тем и драйверов недовольства")

        scope = st.radio(
            "Область тематического моделирования",
            options=["Все отзывы выборки", "Только негатив по выбранному аспекту"],
            horizontal=True,
        )

        topic_df = df.copy()
        if scope == "Только негатив по выбранному аспекту":
            neg_aspect = st.selectbox(
                "Выберите проблемный аспект",
                options=ASPECTS,
                format_func=lambda a: ASPECT_LABELS_RU[a],
                key="topic_neg_aspect",
            )
            if aspect_col(neg_aspect) in topic_df.columns:
                topic_df = topic_df[topic_df[aspect_col(neg_aspect)] == "negative"].reset_index(drop=True)

        if len(topic_df) < 10:
            st.info("Для выделения тем нужно минимум 10 отзывов. Расширьте фильтры.")
        else:
            with st.spinner("Извлечение ключевых тем..."):
                explorer, topic_res = fit_topics_cached(
                    tuple(topic_df["text"].fillna("").astype(str).tolist()),
                    prefer_bertopic=prefer_bertopic,
                    n_topics=n_fallback_topics,
                )

            topic_df["topic_id"] = topic_res.topics
            topic_name_map = dict(zip(topic_res.topic_info["Topic"], topic_res.topic_info["Name"]))
            topic_df["topic_name"] = topic_df["topic_id"].map(topic_name_map)

            backend_label = "BERTopic (UMAP + HDBSCAN + c-TF-IDF)" if topic_res.backend == "bertopic" else "TF-IDF + KMeans (быстрый CPU-режим)"
            st.caption(f"Активный движок тематического моделирования: **{backend_label}** · Проанализировано отзывов: **{len(topic_df)}**")

            tc1, tc2 = st.columns([1.0, 1.2])
            with tc1:
                st.markdown("**Найденные ключевые темы**")
                st.dataframe(
                    topic_res.topic_info[["Topic", "Count", "TopWords"]],
                    use_container_width=True,
                    hide_index=True,
                )

            with tc2:
                if topic_res.coords_2d is not None:
                    plot_df = topic_df.copy()
                    plot_df["x"] = topic_res.coords_2d[:, 0]
                    plot_df["y"] = topic_res.coords_2d[:, 1]
                    fig_scatter = px.scatter(
                        plot_df,
                        x="x",
                        y="y",
                        color="topic_name",
                        hover_data=[c for c in ("rating", "category", "text") if c in plot_df.columns],
                        title="Семантическая карта тем (2D проекция)",
                        height=440,
                    )
                    st.plotly_chart(fig_scatter, use_container_width=True)

            selected_topic = st.selectbox(
                "Посмотреть отзывы внутри темы",
                options=topic_res.topic_info["Topic"].tolist(),
                format_func=lambda tid: f"Тема {tid}: {topic_res.topic_info.loc[topic_res.topic_info['Topic'] == tid, 'TopWords'].iloc[0]}",
            )
            sub_topic_df = topic_df[topic_df["topic_id"] == selected_topic]
            show_cols = [c for c in ("category", "rating", "text") if c in sub_topic_df.columns]
            st.dataframe(sub_topic_df[show_cols].head(15), use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # TAB 4: Live Single Review Analysis & Batch CSV Upload
    # ------------------------------------------------------------------
    with tab_live:
        st.subheader("Интерактивный анализ одного отзыва Ozon")

        examples = {
            "Смешанный (хороший товар, плохая доставка)": (
                "Качество отличное, пластик крепкий, полностью соответствует описанию.",
                "Доставку переносили три раза, коробка пришла помятая.",
                "Сам товар рекомендую, но логистика подвела.",
            ),
            "Негативный (брак + отказ в возврате)": (
                "",
                "Пришёл с явным браком, перестал работать на второй день. Продавец игнорирует в чате и отклонил возврат.",
                "Цена сильно завышена за такое качество.",
            ),
            "Позитивный": (
                "Доставили быстро, упаковано в пупырку и плотную коробку, удобный в использовании.",
                "",
                "За такую цену по скидке Ozon Карты просто находка!",
            ),
        }

        chosen_example = st.selectbox("Быстрый пример отзыва", options=["Свой текст"] + list(examples.keys()))
        default_pros, default_cons, default_comm = (
            examples[chosen_example] if chosen_example in examples else ("", "", "")
        )

        col_p, col_c = st.columns(2)
        pros_input = col_p.text_area("Достоинства", value=default_pros, height=90)
        cons_input = col_c.text_area("Недостатки", value=default_cons, height=90)
        comment_input = st.text_area("Комментарий", value=default_comm, height=90)

        if st.button("Проанализировать отзыв", type="primary"):
            full_text = combine_ozon_fields(comment=comment_input, pros=pros_input, cons=cons_input)
            if not full_text:
                st.warning("Введите текст хотя бы в одно поле.")
            elif not pipeline.is_ready():
                st.error("Модель ABSA ещё не обучена. Запустите `python scripts/generate_demo_data.py`.")
            else:
                st.markdown(f"**Объединённый текст для модели:** `{full_text}`")
                preds = pipeline.predict_one(full_text)

                mentioned_aspects = [a for a in ASPECTS if preds[a]["sentiment"] != "not_mentioned"]
                if not mentioned_aspects:
                    st.info("Модель не обнаружила ярко выраженных аспектов в этом отзыве.")
                else:
                    cols = st.columns(min(3, len(mentioned_aspects)))
                    for idx, aspect in enumerate(mentioned_aspects):
                        info = preds[aspect]
                        sent = info["sentiment"]
                        conf = info["confidence"] * 100
                        color = SENTIMENT_COLORS[sent]
                        with cols[idx % len(cols)]:
                            st.markdown(
                                f"""
                                <div class="aspect-card" style="border-left-color: {color};">
                                    <div class="aspect-title">{ASPECT_LABELS_RU[aspect]}</div>
                                    <div class="aspect-meta">
                                        Тональность: <b style="color:{color}">{SENTIMENT_LABELS_RU[sent]}</b><br/>
                                        Уверенность модели: <b>{conf:.1f}%</b><br/>
                                        <span style="font-size:0.78rem;">{ASPECT_DESCRIPTIONS_RU[aspect]}</span>
                                    </div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

                with st.expander("Показать вероятности по всем 7 аспектам"):
                    prob_rows = []
                    for aspect in ASPECTS:
                        p = preds[aspect]["probs"]
                        prob_rows.append(
                            {
                                "Аспект": ASPECT_LABELS_RU[aspect],
                                "Предсказание": SENTIMENT_LABELS_RU[preds[aspect]["sentiment"]],
                                "Не упомянут": round(p.get("not_mentioned", 0.0), 3),
                                "Негатив": round(p.get("negative", 0.0), 3),
                                "Нейтрально": round(p.get("neutral", 0.0), 3),
                                "Позитив": round(p.get("positive", 0.0), 3),
                            }
                        )
                    st.dataframe(pd.DataFrame(prob_rows), use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("Пакетная разметка CSV-файла с отзывами")
        uploaded = st.file_uploader(
            "Загрузите CSV (колонка `text` или колонки Ozon: `pros`, `cons`, `comment`)",
            type=["csv"],
        )
        if uploaded is not None:
            raw_uploaded = pd.read_csv(uploaded)
            try:
                prepared = prepare_reviews_dataframe(raw_uploaded, text_col="text", min_chars=5)
                if not pipeline.is_ready():
                    st.error("Модель ABSA не найдена.")
                else:
                    with st.spinner(f"Размечаем {len(prepared)} отзывов..."):
                        batch_preds = pipeline.predict_batch(prepared["text"].tolist())
                    enriched = pd.concat([prepared.reset_index(drop=True), batch_preds.reset_index(drop=True)], axis=1)
                    st.success(f"Разметка завершена! Обработано отзывов: {len(enriched)}")
                    st.dataframe(enriched.head(20), use_container_width=True)
                    csv_bytes = enriched.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
                    st.download_button(
                        label="Скачать размеченный CSV-отчёт",
                        data=csv_bytes,
                        file_name="ozon_absa_report.csv",
                        mime="text/csv",
                    )
            except Exception as exc:
                st.error(f"Ошибка обработки файла: {exc}")


if __name__ == "__main__":
    main()
