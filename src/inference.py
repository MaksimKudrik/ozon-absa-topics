"""Unified inference pipeline supporting both Baseline TF-IDF and Fine-tuned Multi-Head RuBERT."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.config import ASPECTS, ID_TO_SENTIMENT, MODELS_DIR, SENTIMENT_CLASSES, aspect_col
from src.models_baseline import TfidfBaselineABSA


class ABSAPipeline:
    """Loads the best available ABSA model (fine-tuned RuBERT if present, otherwise TF-IDF baseline)."""

    def __init__(
        self,
        rubert_dir: str | Path | None = None,
        baseline_path: str | Path | None = None,
    ) -> None:
        self.rubert_dir = Path(rubert_dir) if rubert_dir else MODELS_DIR / "rubert_absa"
        self.baseline_path = Path(baseline_path) if baseline_path else MODELS_DIR / "baseline_tfidf.joblib"
        self.backend: str = "uninitialized"
        self._baseline: TfidfBaselineABSA | None = None
        self._torch: Any = None
        self._tokenizer: Any = None
        self._rubert_model: Any = None
        self._load_best_available()

    def _load_best_available(self) -> None:
        if (self.rubert_dir / "config.json").exists() and (self.rubert_dir / "heads.pt").exists():
            try:
                self._load_rubert()
                self.backend = "rubert_finetuned"
                return
            except Exception:
                pass

        if self.baseline_path.exists():
            self._baseline = TfidfBaselineABSA.load(self.baseline_path)
            self.backend = "tfidf_baseline"

    def _load_rubert(self) -> None:
        import torch
        import torch.nn as nn
        from transformers import AutoModel, AutoTokenizer

        class MultiHeadRuBERT(nn.Module):
            def __init__(self, encoder_dir: str, num_aspects: int, num_classes: int) -> None:
                super().__init__()
                self.encoder = AutoModel.from_pretrained(encoder_dir)
                hidden = self.encoder.config.hidden_size
                self.dropout = nn.Dropout(0.2)
                self.heads = nn.ModuleList([nn.Linear(hidden, num_classes) for _ in range(num_aspects)])

            def forward(self, input_ids: Any, attention_mask: Any) -> list[Any]:
                outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
                pooled = self.dropout(outputs.last_hidden_state[:, 0])
                return [head(pooled) for head in self.heads]

        tokenizer = AutoTokenizer.from_pretrained(str(self.rubert_dir))
        model = MultiHeadRuBERT(str(self.rubert_dir), len(ASPECTS), len(SENTIMENT_CLASSES))
        heads_state = torch.load(self.rubert_dir / "heads.pt", map_location="cpu")
        model.heads.load_state_dict(heads_state)
        model.eval()

        self._torch = torch
        self._tokenizer = tokenizer
        self._rubert_model = model

    def is_ready(self) -> bool:
        return self.backend in {"rubert_finetuned", "tfidf_baseline"}

    def predict_one(self, text: str) -> dict[str, dict[str, Any]]:
        if self.backend == "rubert_finetuned":
            encoded = self._tokenizer(
                text,
                truncation=True,
                max_length=256,
                padding=True,
                return_tensors="pt",
            )
            with self._torch.no_grad():
                logits_list = self._rubert_model(encoded["input_ids"], encoded["attention_mask"])

            result: dict[str, dict[str, Any]] = {}
            for aspect, logits in zip(ASPECTS, logits_list):
                probs = self._torch.softmax(logits[0], dim=-1).cpu().numpy()
                best_idx = int(probs.argmax())
                result[aspect] = {
                    "sentiment": ID_TO_SENTIMENT[best_idx],
                    "confidence": float(probs[best_idx]),
                    "probs": {ID_TO_SENTIMENT[i]: float(probs[i]) for i in range(len(SENTIMENT_CLASSES))},
                }
            return result

        if self.backend == "tfidf_baseline" and self._baseline is not None:
            return self._baseline.predict_one_with_scores(text)

        raise RuntimeError(
            "No trained ABSA model found in models/. Run scripts/generate_demo_data.py or train a model first."
        )

    def predict_batch(self, texts: list[str]) -> pd.DataFrame:
        if self.backend == "tfidf_baseline" and self._baseline is not None:
            return self._baseline.predict(texts)

        rows: list[dict[str, str]] = []
        for text in texts:
            pred = self.predict_one(text)
            rows.append({aspect_col(a): pred[a]["sentiment"] for a in ASPECTS})
        return pd.DataFrame(rows)
