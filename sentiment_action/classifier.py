"""Load the fine-tuned multilingual sentiment model and classify feedback."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


@dataclass
class Sentiment:
    label: str
    confidence: float
    scores: dict[str, float]


class SentimentClassifier:
    def __init__(self, model_dir: str | Path):
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
        self.labels = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]

    @torch.no_grad()
    def predict(self, texts: list[str]) -> list[Sentiment]:
        batch = self.tok(texts, truncation=True, max_length=96, padding=True, return_tensors="pt")
        probs = self.model(**batch).logits.softmax(-1)
        out = []
        for row in probs.tolist():
            best = max(range(len(row)), key=row.__getitem__)
            out.append(Sentiment(self.labels[best], row[best], dict(zip(self.labels, row))))
        return out
