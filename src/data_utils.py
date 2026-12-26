"""Step 1: Loading marketplace reviews, cleaning text, and leakage-free sampling."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from src.config import ASPECTS, HF_DATASET_ID, aspect_col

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
    """Merge structured marketplace fields with explicit section tags for ABSA."""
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


def load_marketplace_dataset(kaggle_input_dir: str = "/kaggle/input") -> pd.DataFrame:
    """Load WB Review Dataset from Kaggle Input if attached, else download from Hugging Face."""
    input_root = Path(kaggle_input_dir)
    if input_root.exists():
        # Look for CSV or Parquet inside /kaggle/input
        candidates = list(input_root.rglob("*.parquet")) + list(input_root.rglob("*.csv"))
        for file_path in candidates:
            name_low = file_path.name.lower()
            if any(key in name_low for key in ("wb", "review", "ozon", "market", "train")):
                print(f"Loading local Kaggle dataset: {file_path}")
                return pd.read_parquet(file_path) if file_path.suffix == ".parquet" else pd.read_csv(file_path)

    print(f"Downloading dataset from Hugging Face: {HF_DATASET_ID} ...")
    from datasets import load_dataset

    ds = load_dataset(HF_DATASET_ID)
    frames = [ds[split].to_pandas() for split in ds.keys()]
    return pd.concat(frames, ignore_index=True)


def preprocess_marketplace_reviews(
    raw_df: pd.DataFrame,
    min_chars: int = 25,
    max_chars: int = 2000,
) -> pd.DataFrame:
    """Clean, build unified `full_text`, drop duplicates, and standardize columns."""
    df = raw_df.copy()

    # Build unified text preserving pros / cons / main text
    df["full_text"] = [
        build_full_review_text(
            text=row.get("text", ""),
            pros=row.get("pros", "") if "pros" in df.columns else "",
            cons=row.get("cons", "") if "cons" in df.columns else "",
        )
        for _, row in df.iterrows()
    ]

    df["text_len"] = df["full_text"].str.len()
    df = df[(df["text_len"] >= min_chars) & (df["text_len"] <= max_chars)].copy()

    # Deduplicate by normalized text
    df["_dedup"] = df["full_text"].str.lower().str.replace(r"\W+", "", regex=True)
    df = df.drop_duplicates(subset=["_dedup"]).drop(columns=["_dedup"]).reset_index(drop=True)

    if "review_id" not in df.columns:
        df.insert(0, "review_id", range(len(df)))
    if "category_label" not in df.columns and "category" in df.columns:
        df["category_label"] = df["category"]

    return df


def split_gold_and_silver_pools(
    df: pd.DataFrame,
    gold_size: int = 400,
    silver_size: int = 4000,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create balanced Gold and Silver pools with ZERO product_id overlap (no data leakage)."""
    # Target balanced share across 1..5 stars so negative/mixed reviews are well covered
    rating_weights = {1: 0.22, 2: 0.18, 3: 0.22, 4: 0.18, 5: 0.20}

    def _sample_balanced(pool: pd.DataFrame, n_total: int) -> pd.DataFrame:
        if len(pool) <= n_total or "rating" not in pool.columns:
            return pool.sample(n=min(len(pool), n_total), random_state=random_state).reset_index(drop=True)

        parts = []
        for star, weight in rating_weights.items():
            sub = pool[pool["rating"] == star]
            take = min(len(sub), int(round(n_total * weight)))
            if take > 0:
                parts.append(sub.sample(n=take, random_state=random_state))
        sampled = pd.concat(parts, ignore_index=True)

        # Top up if needed
        if len(sampled) < n_total:
            used = set(sampled["review_id"])
            rest = pool[~pool["review_id"].isin(used)]
            extra = min(n_total - len(sampled), len(rest))
            if extra > 0:
                sampled = pd.concat(
                    [sampled, rest.sample(n=extra, random_state=random_state)],
                    ignore_index=True,
                )
        return sampled.sample(frac=1.0, random_state=random_state).reset_index(drop=True)

    gold_df = _sample_balanced(df, gold_size)

    # Exclude ALL reviews belonging to products that ended up in Gold (prevents leakage!)
    if "product_id" in df.columns:
        gold_products = set(gold_df["product_id"].dropna())
        remaining = df[~df["product_id"].isin(gold_products)].copy()
    else:
        remaining = df[~df["review_id"].isin(set(gold_df["review_id"]))].copy()

    silver_df = _sample_balanced(remaining, silver_size)
    return gold_df, silver_df


def save_gold_labeling_template(gold_df: pd.DataFrame, output_path: Path) -> pd.DataFrame:
    """Export a clean table for manual Gold-set annotation."""
    keep_cols = [c for c in ("review_id", "product_id", "category_label", "rating", "date", "full_text") if c in gold_df.columns]
    template = gold_df[keep_cols].copy()
    for aspect in ASPECTS:
        template[aspect_col(aspect)] = "not_mentioned"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    template.to_csv(output_path, index=False, encoding="utf-8-sig")
    return template
