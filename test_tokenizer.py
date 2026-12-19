from pathlib import Path

from app.bpe_tokenizer import ADMBPETokenizer


DATA_PATH = (
    "data/processed/training_data_v2.txt"
)

TOKENIZER_PATH = (
    "data/processed/bpe_tokenizer.json"
)

VOCAB_SIZE = 512


def main():

    print("=" * 55)
    print("ADM-LLM BPE TOKENIZER ENGINE")
    print("Developed by Pritam Das")
    print("Alwaysdigimedia LLP")
    print("=" * 55)

    text = Path(DATA_PATH).read_text(
        encoding="utf-8"
    )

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
        "Alwaysdigimedia LLP",
        "What is your name?"
    ]

    print("\n===== TOKENIZATION TEST =====")

    for sample in samples:

        encoded = tokenizer.encode(sample)

        decoded = tokenizer.decode(encoded)

        tokens = tokenizer.tokenize(sample)

        print("\nInput:", sample)

        print("Tokens:", tokens)

        print("Token IDs:", encoded)

        print("Original Characters:", len(sample))

        print("BPE Tokens:", len(encoded))

        print("Decoded:", decoded)

        assert decoded == sample

    print("\nBPE TOKENIZER TRAINING SUCCESSFUL")


if __name__ == "__main__":

    main()