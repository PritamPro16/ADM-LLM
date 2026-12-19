import re
import json
import random
import hashlib
import unicodedata

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

SOURCE_DIR = BASE_DIR / "data/corpus_v3"

OUTPUT_PATH = (
    BASE_DIR / "data/processed/training_data_v3.txt"
)

REPORT_PATH = (
    BASE_DIR / "data/reports/dataset_report_v3.json"
)

TARGET_CHARACTERS = 1_000_000

random.seed(42)


def clean_text(text):

    text = unicodedata.normalize("NFKC", text)

    text = text.replace("\r\n", "\n")

    text = re.sub(r"[ \t]+", " ", text)

    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def build_dataset():

    SOURCE_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(SOURCE_DIR.rglob("*.txt"))

    existing_dataset = (
        BASE_DIR / "data/processed/training_data_v2.txt"
    )

    if existing_dataset.exists():
        files.append(existing_dataset)

    documents = []

    seen = set()

    print("=" * 60)
    print("ADM-LLM V0.3 DATASET BUILDER")
    print("=" * 60)

    for file in files:

        text = file.read_text(
            encoding="utf-8-sig",
            errors="replace"
        )

        text = clean_text(text)

        if not text:
            continue

        paragraphs = re.split(r"\n\s*\n", text)

        for paragraph in paragraphs:

            paragraph = paragraph.strip()

            if not paragraph:
                continue

            fingerprint = hashlib.sha256(
                paragraph.encode("utf-8")
            ).hexdigest()

            if fingerprint in seen:
                continue

            seen.add(fingerprint)

            documents.append(paragraph)

        print(
            f"Loaded: {file.name} | "
            f"{len(text):,} characters"
        )

    random.shuffle(documents)

    corpus = "\n\n".join(documents)

    available = len(corpus)

    print("\nAvailable characters:", f"{available:,}")

    if available < TARGET_CHARACTERS:

        print(
            "Additional characters required:",
            f"{TARGET_CHARACTERS - available:,}"
        )

        print("\nAdd more original text files.")

        print("Dataset target not reached.")

        return

    corpus = corpus[:TARGET_CHARACTERS]

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    OUTPUT_PATH.write_text(
        corpus,
        encoding="utf-8",
        newline="\n"
    )

    report = {
        "model": "ADM-LLM",
        "version": "0.3.0",
        "source_files": len(files),
        "unique_paragraphs": len(documents),
        "characters": len(corpus),
        "words": len(corpus.split()),
        "size_bytes": len(corpus.encode("utf-8")),
        "target_reached": True
    }

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_PATH.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\nDATASET BUILD SUCCESSFUL")

    for key, value in report.items():
        print(f"{key:25}: {value}")

    print("\nDataset saved:", OUTPUT_PATH)


if __name__ == "__main__":

    build_dataset()