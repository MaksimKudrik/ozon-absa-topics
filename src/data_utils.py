"""Stage 1: Data loading, pros/cons/text assembly, deduplication, and leakage-free sampling."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from datasets import load_dataset

from src.config import ASPECTS, DATASET_ID, aspect_col

_URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_SPACE_RE = re.compile(r"\s+")
_EMPTY_MARKERS = {"", "-", "—", "нет", "нету", "none", "nan", "null"}


def clean_text(value: object) -> str:
    """Remove URLs and normalize whitespace."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = str(value).strip()
    text = _URL_RE.sub(" ", text)
    text = _SPACE_RE.sub(" ", text).strip()
    return text


def build_full_review_text(
    text: object = "",
    pros: object = "",
    cons: object = "",
) -> str:
    """Assemble structured marketplace fields with explicit section markers."""
    parts: list[str] = []

    pros_c = clean_text(pros)
    cons_c = clean_text(cons)
    text_c = clean_text(text)

    if pros_c.lower() not in _EMPTY_MARKERS:
        parts.append(f"[Достоинства] {pros_c}")
    if cons_c.lower() not in _EMPTY_MARKERS:
        parts.append(f"[Недостатки] {cons_c}")
    if text_c.lower() not in _EMPTY_MARKERS:
        parts.append(f"[Комментарий] {text_c}")

    return " ".join(parts).strip()


def load_wb_dataset(dataset_id: str = DATASET_ID) -> pd.DataFrame:
    """Load Hplss/wb-review-dataset from Hugging Face into a single DataFrame."""
    ds = load_dataset(dataset_id)
    return pd.concat([ds[split].to_pandas() for split in ds.keys()], ignore_index=True)


def preprocess_reviews(
    raw_df: pd.DataFrame,
    min_chars: int = 25,
    max_chars: int = 2000,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Build `full_text`, drop empty/too-short/duplicate reviews, and return stats."""
    df = raw_df.copy()
    n_raw = len(df)
    n_missing_text = int(df["text"].isna().sum()) if "text" in df.columns else 0

    df["full_text"] = [
        build_full_review_text(
            text=row.get("text", ""),
            pros=row.get("pros", ""),
            cons=row.get("cons", ""),
        )
        for _, row in df.iterrows()
    ]

    # Count how many rows had empty `text` but got rescued by `pros`/`cons`
    rescued_mask = df["text"].isna() & (df["full_text"].str.len() >= min_chars)
    n_rescued = int(rescued_mask.sum())

    df["text_len"] = df["full_text"].str.len()
    df = df[(df["text_len"] >= min_chars) & (df["text_len"] <= max_chars)].copy()
    n_after_len = len(df)

    df["_dedup"] = df["full_text"].str.lower().str.replace(r"\W+", "", regex=True)
    df = df.drop_duplicates(subset=["_dedup"]).drop(columns=["_dedup"]).reset_index(drop=True)
    n_final = len(df)

    stats = {
        "raw_rows": n_raw,
        "missing_text_raw": n_missing_text,
        "rescued_via_pros_cons": n_rescued,
        "after_length_filter": n_after_len,
        "after_dedup": n_final,
        "duplicates_removed": n_after_len - n_final,
    }
    return df, stats


def _sample_stratified(
    pool: pd.DataFrame,
    n_total: int,
    random_state: int = 42,
) -> pd.DataFrame:
    """Balance samples across both 1..5 star ratings and all 7 product categories."""
    rating_weights = {1: 0.22, 2: 0.16, 3: 0.20, 4: 0.18, 5: 0.24}
    categories = sorted(pool["category_label"].dropna().unique().tolist())
    per_cat_target = max(1, n_total // max(1, len(categories)))

    parts: list[pd.DataFrame] = []
    for cat in categories:
        cat_df = pool[pool["category_label"] == cat]
        for star, w in rating_weights.items():
            sub = cat_df[cat_df["rating"] == star]
            take = min(len(sub), max(1, int(round(per_cat_target * w))))
            if take > 0:
                parts.append(sub.sample(n=take, random_state=random_state))

    sampled = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["review_id"])

    if len(sampled) > n_total:
        sampled = sampled.sample(n=n_total, random_state=random_state)
    elif len(sampled) < n_total:
        used_ids = set(sampled["review_id"])
        rest = pool[~pool["review_id"].isin(used_ids)]
        extra = min(n_total - len(sampled), len(rest))
        if extra > 0:
            sampled = pd.concat(
                [sampled, rest.sample(n=extra, random_state=random_state)],
                ignore_index=True,
            )

    return sampled.sample(frac=1.0, random_state=random_state).reset_index(drop=True)


def split_gold_and_silver_pools(
    df: pd.DataFrame,
    gold_size: int = 350,
    silver_size: int = 4000,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create balanced Gold and Silver pools with ZERO product_id overlap (no data leakage)."""
    gold_df = _sample_stratified(df, n_total=gold_size, random_state=random_state)

    # Remove ALL reviews sharing a product_id with Gold
    gold_products = set(gold_df["product_id"].dropna())
    remaining = df[~df["product_id"].isin(gold_products)].copy()

    silver_df = _sample_stratified(remaining, n_total=silver_size, random_state=random_state)
    return gold_df, silver_df


def save_gold_labeling_template(gold_df: pd.DataFrame, output_path: Path) -> pd.DataFrame:
    """Save a clean UTF-8-SIG CSV template ready for manual Gold annotation."""
    cols = ["review_id", "product_id", "category_label", "rating", "date", "full_text"]
    template = gold_df[[c for c in cols if c in gold_df.columns]].copy()
    for aspect in ASPECTS:
        template[aspect_col(aspect)] = "not_mentioned"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    template.to_csv(output_path, index=False, encoding="utf-8-sig")
    return template
