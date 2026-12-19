import time
import argparse

from app.checkpoint import ADMCheckpoint
from app.generator import ADMTextGenerator


def main():

    parser = argparse.ArgumentParser(
        description="ADM-LLM Text Generation"
    )

    parser.add_argument(
        "--prompt",
        type=str,
        default="Artificial intelligence"
    )

    parser.add_argument(
        "--tokens",
        type=int,
        default=150
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=10
    )

    parser.add_argument(
        "--model",
        type=str,
        default="checkpoints/adm_llm_v1.npz"
    )

    args = parser.parse_args()

    print("=" * 55)
    print("ADM-LLM INFERENCE ENGINE")
    print("Developed by Pritam Das")
    print("Alwaysdigimedia LLP")
    print("=" * 55)

    # Load trained model
    model, tokenizer = ADMCheckpoint.load(
        model_path=args.model,
        tokenizer_path=(
            "data/processed/tokenizer.json"
        )
    )

    generator = ADMTextGenerator(
        model=model,
        tokenizer=tokenizer
    )

    print("\nPrompt:", args.prompt)

    print("Temperature:", args.temperature)

    print("Top-K:", args.top_k)

    print("Generation Limit:", args.tokens)

    print("\nGENERATING TEXT...\n")

    start_time = time.perf_counter()

    try:

        generated_text = generator.generate(
            prompt=args.prompt,
            max_new_tokens=args.tokens,
            temperature=args.temperature,
            top_k=args.top_k
        )

    except ValueError as error:

        print("Generation Error:", error)

        return

    elapsed = (
        time.perf_counter() - start_time
    )

    tokens_per_second = (
        args.tokens / max(elapsed, 1e-9)
    )

    print("=" * 55)

    print("ADM-LLM GENERATED TEXT")

    print("=" * 55)

    print(generated_text)

    print("\n" + "=" * 55)

    print(
        "Generation Time:",
        round(elapsed, 2),
        "seconds"
    )

    print(
        "Tokens Per Second:",
        round(tokens_per_second, 2)
    )

    print("Generated Tokens:", args.tokens)

    print("=" * 55)


if __name__ == "__main__":

    main()