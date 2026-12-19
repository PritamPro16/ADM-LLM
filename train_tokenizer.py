from pathlib import Path
from app.bpe_tokenizer import ADMBPETokenizer


BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data/processed/training_data_v2.txt"

TOKENIZER_PATH = BASE_DIR / "data/processed/bpe_tokenizer.json"

VOCAB_SIZE = 512


def main():

    print("=" * 55)
    print("ADM-LLM BPE TOKENIZER ENGINE")
    print("Developed by Pritam Das")
    print("Alwaysdigimedia LLP")
    print("=" * 55)

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    text = DATA_PATH.read_text(
        encoding="utf-8-sig"
    )

    if not text.strip():
        raise ValueError("Training dataset is empty")

    print("Dataset Characters:", len(text))

    tokenizer = ADMBPETokenizer()

    tokenizer.fit(
        text,
        vocab_size=VOCAB_SIZE,
        min_frequency=2
    )

    tokenizer.save(TOKENIZER_PATH)

    samples = [
        "Artificial intelligence",
        "Machine learning",
        "Python programming",
        "Digital marketing",
        "Alwaysdigimedia LLP"
    ]

    for sample in samples:

        encoded = tokenizer.encode(sample)
        decoded = tokenizer.decode(encoded)

        assert decoded == sample

        print("\nInput:", sample)
        print("Token IDs:", encoded)
        print("BPE Tokens:", len(encoded))
        print("Decoded:", decoded)
        print("Test: PASSED")

    print("\nFinal Vocabulary:", tokenizer.vocab_size)

    print("BPE TOKENIZER TRAINING SUCCESSFUL")


if __name__ == "__main__":
    main()