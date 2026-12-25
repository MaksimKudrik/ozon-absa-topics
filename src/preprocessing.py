"""Text cleaning, Ozon field assembly, deduplication, and stratified sampling."""

from __future__ import annotations

import re
import pandas as pd


_URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")
_REPEAT_PUNCT_RE = re.compile(r"([!?.,])\1{2,}")


def clean_text(text: str | None) -> str:
    """Normalize whitespace, strip URLs, and collapse excessive punctuation."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    value = str(text).strip()
    value = _URL_RE.sub(" ", value)
    value = _REPEAT_PUNCT_RE.sub(r"\1\1", value)
    value = _WHITESPACE_RE.sub(" ", value).strip()
    return value


def combine_ozon_fields(
    comment: str | None = "",
    pros: str | None = "",
    cons: str | None = "",
) -> str:
    """Combine Ozon structured fields with explicit markers for ABSA models."""
    parts: list[str] = []
    pros_clean = clean_text(pros)
    cons_clean = clean_text(cons)
    comment_clean = clean_text(comment)

    if pros_clean and pros_clean.lower() not in {"-", "нет", "none", "nan"}:
        parts.append(f"[Достоинства] {pros_clean}")
    if cons_clean and cons_clean.lower() not in {"-", "нет", "none", "nan"}:
        parts.append(f"[Недостатки] {cons_clean}")
    if comment_clean and comment_clean.lower() not in {"-", "нет", "none", "nan"}:
        parts.append(f"[Комментарий] {comment_clean}")

    return " ".join(parts).strip()


def prepare_reviews_dataframe(
    df: pd.DataFrame,
    text_col: str = "text",
    pros_col: str | None = "pros",
    cons_col: str | None = "cons",
    comment_col: str | None = "comment",
    min_chars: int = 15,
    max_chars: int = 2000,
) -> pd.DataFrame:
    """Standardize raw review dataframe: build unified `text`, clean, deduplicate."""
    out = df.copy()

    if text_col not in out.columns:
        has_structured = any(
            col is not None and col in out.columns
            for col in (pros_col, cons_col, comment_col)
        )
        if not has_structured:
            raise ValueError(
                f"Neither '{text_col}' nor structured Ozon columns ({pros_col}, {cons_col}, {comment_col}) found."
            )
        out[text_col] = [
            combine_ozon_fields(
                comment=row.get(comment_col, "") if comment_col in out.columns else "",
                pros=row.get(pros_col, "") if pros_col in out.columns else "",
                cons=row.get(cons_col, "") if cons_col in out.columns else "",
            )
            for _, row in out.iterrows()
        ]
    else:
        out[text_col] = out[text_col].map(clean_text)

    out["text_len"] = out[text_col].str.len()
    out = out[(out["text_len"] >= min_chars) & (out["text_len"] <= max_chars)].copy()
    out["_dedup_key"] = out[text_col].str.lower().str.replace(r"\W+", "", regex=True)
    out = out.drop_duplicates(subset=["_dedup_key"]).drop(columns=["_dedup_key"])
    out = out.reset_index(drop=True)

    if "review_id" not in out.columns:
        out.insert(0, "review_id", [f"rev_{i:06d}" for i in range(len(out))])

    return out


def stratified_sample_by_rating(
    df: pd.DataFrame,
    n_samples: int,
    rating_col: str = "rating",
    negative_boost: bool = True,
    random_state: int = 42,
) -> pd.DataFrame:
    """Sample reviews with balanced rating representation (boosts 1-3 star reviews)."""
    if len(df) <= n_samples:
        return df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)

    if rating_col not in df.columns:
        return df.sample(n=n_samples, random_state=random_state).reset_index(drop=True)

    ratings = sorted(df[rating_col].dropna().unique().tolist())
    if not ratings:
        return df.sample(n=n_samples, random_state=random_state).reset_index(drop=True)

    if negative_boost and set(ratings).issubset({1, 2, 3, 4, 5}):
        # Give balanced share across star ratings so negative/mixed reviews are well covered
        target_weights = {1: 0.22, 2: 0.18, 3: 0.22, 4: 0.18, 5: 0.20}
    else:
        target_weights = {r: 1.0 / len(ratings) for r in ratings}

    sampled_parts: list[pd.DataFrame] = []
    remaining_budget = n_samples
    available_counts = df[rating_col].value_counts().to_dict()

    for rating in ratings:
        group = df[df[rating_col] == rating]
        desired = int(round(n_samples * target_weights.get(rating, 1.0 / len(ratings))))
        take = min(len(group), desired, remaining_budget)
        if take > 0:
            sampled_parts.append(group.sample(n=take, random_state=random_state))
            remaining_budget -= take

    sampled = pd.concat(sampled_parts, ignore_index=True) if sampled_parts else df.iloc[0:0].copy()

    # Fill any remaining shortfall from unsampled rows
    if len(sampled) < n_samples and "review_id" in df.columns:
        used_ids = set(sampled["review_id"])
        pool = df[~df["review_id"].isin(used_ids)]
        extra = min(n_samples - len(sampled), len(pool))
        if extra > 0:
            sampled = pd.concat(
                [sampled, pool.sample(n=extra, random_state=random_state)],
                ignore_index=True,
            )

    return sampled.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
