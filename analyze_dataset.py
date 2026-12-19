import re
import json

from pathlib import Path
from collections import Counter

from app.bpe_tokenizer import ADMBPETokenizer


BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = (
    BASE_DIR / "data/processed/training_data_v2.txt"
)

TOKENIZER_PATH = (
    BASE_DIR / "data/processed/bpe_tokenizer.json"
)

text = DATA_PATH.read_text(encoding="utf-8-sig")

tokenizer = ADMBPETokenizer()
tokenizer.load(TOKENIZER_PATH)

tokens = tokenizer.encode(text)

words = re.findall(r"\b\w+\b", text.lower())

lines = [
    line.strip()
    for line in text.splitlines()
    if line.strip()
]

line_counts = Counter(lines)

duplicate_lines = sum(
    count - 1
    for count in line_counts.values()
    if count > 1
)

token_counts = Counter(tokens)

report = {
    "characters": len(text),
    "size_kb": round(
        len(text.encode("utf-8")) / 1024, 2
    ),
    "total_words": len(words),
    "unique_words": len(set(words)),
    "total_tokens": len(tokens),
    "vocabulary_size": tokenizer.vocab_size,
    "used_vocabulary": len(token_counts),
    "total_lines": len(lines),
    "duplicate_lines": duplicate_lines,
    "questions": text.count("User:"),
    "answers": text.count("Assistant:"),
    "parameters": 955648,
    "tokens_per_parameter": round(
        len(tokens) / 955648, 6
    )
}

print("=" * 60)
print("ADM-LLM V0.3 DATASET ANALYSIS")
print("=" * 60)

for key, value in report.items():

    print(
        f"{key.replace('_', ' ').title():25}: {value}"
    )

print("\nMOST COMMON WORDS")
print("-" * 40)

for word, count in Counter(words).most_common(20):
    print(f"{word:20} {count}")

report_path = (
    BASE_DIR / "data/reports/dataset_analysis_v3.json"
)

report_path.parent.mkdir(
    parents=True,
    exist_ok=True
)

report_path.write_text(
    json.dumps(report, indent=4),
    encoding="utf-8"
)

print("\nReport saved:", report_path)

print("\nDATASET ANALYSIS COMPLETED")