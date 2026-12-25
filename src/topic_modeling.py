"""Topic modeling module: BERTopic wrapper + lightweight TF-IDF/KMeans fallback for CPU demos."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from src.config import DEFAULT_EMBEDDING_MODEL, RUSSIAN_STOPWORDS


@dataclass
class TopicResult:
    topics: list[int]
    topic_info: pd.DataFrame
    coords_2d: np.ndarray | None
    backend: str


class TopicExplorer:
    """Unified interface for BERTopic (primary) and TF-IDF+KMeans (fast CPU fallback)."""

    def __init__(
        self,
        prefer_bertopic: bool = True,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        min_topic_size: int = 10,
        n_fallback_topics: int = 8,
    ) -> None:
        self.prefer_bertopic = prefer_bertopic
        self.embedding_model = embedding_model
        self.min_topic_size = min_topic_size
        self.n_fallback_topics = n_fallback_topics
        self.backend = "unfitted"
        self._bertopic_model: Any = None
        self._tfidf: TfidfVectorizer | None = None
        self._kmeans: KMeans | None = None
        self.topic_info_: pd.DataFrame = pd.DataFrame()

    def fit_transform(self, texts: list[str]) -> TopicResult:
        clean_texts = [str(t or "").strip() for t in texts]
        if len(clean_texts) < 6:
            info = pd.DataFrame(
                [{"Topic": 0, "Count": len(clean_texts), "Name": "0_общая_тема", "TopWords": "отзыв"}]
            )
            self.topic_info_ = info
            self.backend = "trivial"
            return TopicResult(topics=[0] * len(clean_texts), topic_info=info, coords_2d=None, backend="trivial")

        if self.prefer_bertopic:
            try:
                return self._fit_bertopic(clean_texts)
            except Exception:
                # Gracefully fall back if bertopic / umap / hdbscan is unavailable locally
                pass

        return self._fit_tfidf_kmeans(clean_texts)

    def _fit_bertopic(self, texts: list[str]) -> TopicResult:
        from bertopic import BERTopic
        from hdbscan import HDBSCAN
        from sentence_transformers import SentenceTransformer
        from umap import UMAP

        embedder = SentenceTransformer(self.embedding_model)
        embeddings = embedder.encode(texts, show_progress_bar=False, normalize_embeddings=True)

        n_neighbors = min(15, max(3, len(texts) // 10))
        umap_model = UMAP(
            n_neighbors=n_neighbors,
            n_components=5,
            min_dist=0.0,
            metric="cosine",
            random_state=42,
        )
        hdbscan_model = HDBSCAN(
            min_cluster_size=max(5, min(self.min_topic_size, len(texts) // 8)),
            metric="euclidean",
            cluster_selection_method="eom",
            prediction_data=True,
        )
        vectorizer_model = CountVectorizer(
            stop_words=RUSSIAN_STOPWORDS,
            ngram_range=(1, 2),
            min_df=2,
        )

        topic_model = BERTopic(
            embedding_model=embedder,
            umap_model=umap_model,
            hdbscan_model=hdbscan_model,
            vectorizer_model=vectorizer_model,
            language="multilingual",
            calculate_probabilities=False,
            verbose=False,
        )
        topics, _ = topic_model.fit_transform(texts, embeddings=embeddings)

        # Reduce 2D coordinates for scatter visualization
        coords_2d = UMAP(
            n_neighbors=n_neighbors, n_components=2, min_dist=0.1, metric="cosine", random_state=42
        ).fit_transform(embeddings)

        info = topic_model.get_topic_info().copy()
        top_words = []
        for topic_id in info["Topic"]:
            words = topic_model.get_topic(topic_id) or []
            top_words.append(", ".join([w for w, _ in words[:6]]))
        info["TopWords"] = top_words

        self._bertopic_model = topic_model
        self.topic_info_ = info
        self.backend = "bertopic"
        return TopicResult(topics=[int(t) for t in topics], topic_info=info, coords_2d=coords_2d, backend="bertopic")

    def _fit_tfidf_kmeans(self, texts: list[str]) -> TopicResult:
        vectorizer = TfidfVectorizer(
            stop_words=RUSSIAN_STOPWORDS,
            ngram_range=(1, 2),
            max_features=4000,
            min_df=2,
            sublinear_tf=True,
        )
        x_mat = vectorizer.fit_transform(texts)
        n_clusters = max(2, min(self.n_fallback_topics, len(texts) // 8))
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(x_mat)

        terms = np.array(vectorizer.get_feature_names_out())
        rows = []
        for topic_id in range(n_clusters):
            center = kmeans.cluster_centers_[topic_id]
            top_idx = center.argsort()[::-1][:6]
            words = [str(terms[i]) for i in top_idx if center[i] > 0]
            label_str = f"{topic_id}_" + "_".join(words[:3]) if words else f"{topic_id}_тема"
            rows.append(
                {
                    "Topic": int(topic_id),
                    "Count": int((labels == topic_id).sum()),
                    "Name": label_str,
                    "TopWords": ", ".join(words),
                }
            )

        info = pd.DataFrame(rows).sort_values("Count", ascending=False).reset_index(drop=True)

        coords_2d = None
        if x_mat.shape[0] >= 3 and x_mat.shape[1] >= 2:
            coords_2d = PCA(n_components=2, random_state=42).fit_transform(x_mat.toarray())

        self._tfidf = vectorizer
        self._kmeans = kmeans
        self.topic_info_ = info
        self.backend = "tfidf_kmeans_fallback"
        return TopicResult(
            topics=[int(t) for t in labels],
            topic_info=info,
            coords_2d=coords_2d,
            backend="tfidf_kmeans_fallback",
        )

    def predict_one(self, text: str) -> tuple[int, str]:
        """Assign an existing topic ID and readable name to a single new review."""
        if self.backend == "bertopic" and self._bertopic_model is not None:
            topics, _ = self._bertopic_model.transform([text])
            topic_id = int(topics[0])
        elif self.backend == "tfidf_kmeans_fallback" and self._tfidf is not None and self._kmeans is not None:
            vec = self._tfidf.transform([text])
            topic_id = int(self._kmeans.predict(vec)[0])
        else:
            return -1, "Не определена"

        match = self.topic_info_[self.topic_info_["Topic"] == topic_id]
        name = str(match["Name"].iloc[0]) if not match.empty else f"Тема {topic_id}"
        return topic_id, name
