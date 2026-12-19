import time
import argparse

from pathlib import Path

from app.checkpoint_v2 import ADMCheckpointV2
from app.generator_v2 import ADMTextGeneratorV2


BASE_DIR = Path(__file__).resolve().parent

CHECKPOINT_DIR = BASE_DIR / "checkpoints/v2"


def main():

    parser = argparse.ArgumentParser(
        description="ADM-LLM V0.2 Text Generation"
    )

    parser.add_argument(
        "--prompt",
        type=str,
        default="Artificial intelligence"
    )

    parser.add_argument(
        "--tokens",
        type=int,
        default=100
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=20
    )

    parser.add_argument(
        "--model",
        choices=["best", "final"],
        default="best"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    print("=" * 60)
    print("ADM-LLM V0.2 INFERENCE ENGINE")
    print("Developed by Pritam Das")
    print("Alwaysdigimedia LLP")
    print("=" * 60)

    model, tokenizer, metadata = (
        ADMCheckpointV2.load(
            CHECKPOINT_DIR,
            model_type=args.model
        )
    )

    generator = ADMTextGeneratorV2(
        model=model,
        tokenizer=tokenizer,
        context_length=metadata[
            "training_sequence_length"
        ],
        seed=args.seed
    )

    print("\nPrompt:", args.prompt)
    print("Temperature:", args.temperature)
    print("Top-K:", args.top_k)
    print("Generation Limit:", args.tokens)

    start_time = time.perf_counter()

    result = generator.generate(
        prompt=args.prompt,
        max_new_tokens=args.tokens,
        temperature=args.temperature,
        top_k=args.top_k
    )

    elapsed = time.perf_counter() - start_time

    print("\n" + "=" * 60)
    print("ADM-LLM RESPONSE")
    print("=" * 60)

    print(result)

    print("\n" + "=" * 60)

    print(
        "Generation Time:",
        round(elapsed, 2),
        "seconds"
    )

    print(
        "Tokens Per Second:",
        round(
            args.tokens / max(elapsed, 1e-9),
            2
        )
    )

    print("Generated Tokens:", args.tokens)


if __name__ == "__main__":
    main()