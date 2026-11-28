"""Fine-tune a multilingual transformer on Arabic + English sentiment, compare with a TF-IDF baseline.

Usage:
    python scripts/train_sentiment.py            # writes models/sentiment and results/sentiment_metrics.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from sentiment_action.data import LABELS, LANGUAGES, load_bilingual

ROOT = Path(__file__).resolve().parents[1]


def metrics(y_true, y_pred) -> dict:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "negative_f1": round(float(f1_score(y_true, y_pred, labels=[2], average="macro")), 4),
    }


def tfidf_baseline(data, per_lang) -> dict:
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)
    clf = LogisticRegression(max_iter=2000, C=2.0)
    clf.fit(vec.fit_transform(data["train"]["text"]), data["train"]["label"])
    return {
        lang: metrics(per_lang[lang]["test"]["label"], clf.predict(vec.transform(per_lang[lang]["test"]["text"])))
        for lang in LANGUAGES
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    parser.add_argument("--max-length", type=int, default=96)
    parser.add_argument("--lr", type=float, default=4e-5)
    parser.add_argument("--epochs", type=float, default=5)
    args = parser.parse_args()

    data, per_lang = load_bilingual()
    print({k: len(v) for k, v in data.items()})

    baseline = tfidf_baseline(data, per_lang)
    print("TF-IDF baseline:", baseline)

    tok = AutoTokenizer.from_pretrained(args.model)
    encode = lambda b: tok(b["text"], truncation=True, max_length=args.max_length)
    enc = data.map(encode, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=3, id2label=dict(enumerate(LABELS)), label2id={l: i for i, l in enumerate(LABELS)}
    )

    def compute_metrics(p):
        return metrics(p.label_ids, np.argmax(p.predictions, axis=-1))

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(ROOT / "checkpoints"),
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            per_device_train_batch_size=16,
            per_device_eval_batch_size=64,
            warmup_steps=115,     # ~10% of 1,150 total steps
            weight_decay=0.01,
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=1,
            load_best_model_at_end=True,
            metric_for_best_model="macro_f1",
            logging_steps=50,
            report_to=[],
            seed=42,
        ),
        train_dataset=enc["train"],
        eval_dataset=enc["validation"],
        data_collator=DataCollatorWithPadding(tok),
        compute_metrics=compute_metrics,
    )
    trainer.train()

    results = {"model": args.model, "baseline_tfidf_logreg": baseline, "fine_tuned": {}}
    for lang in LANGUAGES:
        test = per_lang[lang]["test"].map(encode, batched=True)
        preds = np.argmax(trainer.predict(test).predictions, axis=-1)
        results["fine_tuned"][lang] = metrics(test["label"], preds)
        print(f"\n== {lang} ==\n" + classification_report(test["label"], preds, target_names=LABELS, digits=3))

    out = ROOT / "models" / "sentiment"
    trainer.save_model(out)
    tok.save_pretrained(out)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "sentiment_metrics.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
