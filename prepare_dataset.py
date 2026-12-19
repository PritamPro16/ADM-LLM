import json

from pathlib import Path
from app.dataset_builder import ADMDatasetBuilder


BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"

OUTPUT_PATH = DATA_DIR / "processed" / "training_data_v2.txt"

REPORT_PATH = DATA_DIR / "reports" / "dataset_report.json"


def main():

    print("=" * 55)
    print("ADM-LLM DATASET ENGINE")
    print("Developed by Pritam Das")
    print("Alwaysdigimedia LLP")
    print("=" * 55)

    builder = ADMDatasetBuilder()

    # Create required directories
    for folder in [
        "raw",
        "knowledge",
        "instructions",
        "processed",
        "reports"
    ]:

        (DATA_DIR / folder).mkdir(
            parents=True,
            exist_ok=True
        )

    # Load original training dataset
    original_path = (
        DATA_DIR / "raw" / "training_data.txt"
    )

    if original_path.exists():

        text = original_path.read_text(
            encoding="utf-8-sig"
        )

        builder.add_document(text)

        print("Original dataset loaded")

    else:

        print("Warning: Original dataset not found")

    # Load knowledge documents
    builder.load_knowledge(
        DATA_DIR / "knowledge"
    )

    # Load question-answer dataset
    builder.load_instructions(
        DATA_DIR / "instructions"
    )

    # Build combined corpus
    corpus = builder.build_corpus()

    if not corpus.strip():

        raise ValueError(
            "No training data found. "
            "Add text files to data/knowledge."
        )

    # Calculate dataset statistics
    stats = builder.statistics(corpus)

    print("\n===== DATASET STATISTICS =====")

    print("Documents:", stats["documents"])
    print("QA Pairs:", stats["qa_pairs"])
    print("Total Characters:", stats["characters"])
    print("Total Words:", stats["words"])
    print("Unique Words:", stats["unique_words"])
    print("Vocabulary Size:", stats["vocabulary_size"])

    # Save dataset
    builder.save(
        corpus,
        OUTPUT_PATH
    )

    # Save report
    builder.save_report(
        corpus,
        REPORT_PATH
    )

    print("\nDATASET PREPARATION SUCCESSFUL")

    print("Dataset Location:", OUTPUT_PATH)


if __name__ == "__main__":

    main()