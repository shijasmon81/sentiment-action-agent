"""Arabic + English sentiment data (tweets, 3 classes) from the multilingual-sentiments dataset."""
from __future__ import annotations

import re

from datasets import DatasetDict, concatenate_datasets, load_dataset

LABELS = ["positive", "neutral", "negative"]   # dataset ids 0, 1, 2
LANGUAGES = ["english", "arabic"]
_BASE = "hf://datasets/tyqiangz/multilingual-sentiments@refs%2Fconvert%2Fparquet/"
_ESCAPE = re.compile(r"\\u([0-9a-fA-F]{4})")


def clean_text(text: str) -> str:
    """Decode literal \\uXXXX escapes left in the raw tweets and normalise whitespace."""
    text = _ESCAPE.sub(lambda m: chr(int(m.group(1), 16)), text)
    text = text.replace('""', '"').strip().strip('"')
    return re.sub(r"\s+", " ", text)


def load_language(lang: str) -> DatasetDict:
    files = {split: f"{_BASE}{lang}/{split}/0000.parquet" for split in ("train", "validation", "test")}
    ds = load_dataset("parquet", data_files=files)
    return ds.map(lambda x: {"text": clean_text(x["text"]), "language": lang}, remove_columns=["source"])


def load_bilingual() -> tuple[DatasetDict, dict[str, DatasetDict]]:
    """Return (combined train/validation/test, per-language splits for reporting)."""
    per_lang = {lang: load_language(lang) for lang in LANGUAGES}
    combined = DatasetDict({
        split: concatenate_datasets([per_lang[l][split] for l in LANGUAGES]).shuffle(seed=42)
        for split in ("train", "validation", "test")
    })
    return combined, per_lang
