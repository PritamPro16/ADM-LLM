import csv
import time
import json
import shutil
import numpy as np

from pathlib import Path

from app.bpe_tokenizer import ADMBPETokenizer
from app.model_v2 import ADMLanguageModelV2
from app.dataset_v2 import ADMDatasetV2
from app.loss import ADMCrossEntropyLoss
from app.optimizer import ADMAdamOptimizer


BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data/processed/training_data_v2.txt"

TOKENIZER_PATH = BASE_DIR / "data/processed/bpe_tokenizer.json"

CHECKPOINT_DIR = BASE_DIR / "checkpoints/v2"

TRAINING_STEPS = 1000
BATCH_SIZE = 4
SEQUENCE_LENGTH = 64
LEARNING_RATE = 0.0005
EVAL_INTERVAL = 50


def save_model(model, filepath):

    weights = {
        name: param.copy()
        for name, param, _
        in model.named_parameters()
    }

    np.savez_compressed(filepath, **weights)

    print("Checkpoint saved:", filepath.name)


def evaluate(model, dataset, criterion):

    losses = []

    dataset.rng = np.random.default_rng(100)

    for _ in range(5):

        X, Y = dataset.get_batch(BATCH_SIZE)

        logits, _ = model.forward(X)

        loss = criterion.forward(logits, Y)

        losses.append(float(loss))

    return float(np.mean(losses))


def main():

    print("=" * 60)
    print("ADM-LLM V0.2 TRAINING ENGINE")
    print("Developed by Pritam Das")
    print("Alwaysdigimedia LLP")
    print("=" * 60)

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    text = DATA_PATH.read_text(
        encoding="utf-8-sig"
    )

    tokenizer = ADMBPETokenizer()

    tokenizer.load(TOKENIZER_PATH)

    # Split dataset
    split_index = int(len(text) * 0.9)

    train_text = text[:split_index]
    val_text = text[split_index:]

    train_tokens = len(tokenizer.encode(train_text))
    val_tokens = len(tokenizer.encode(val_text))

    sequence_length = min(
        SEQUENCE_LENGTH,
        train_tokens - 1,
        val_tokens - 1
    )

    if sequence_length < 8:
        raise ValueError("Dataset is too small")

    train_dataset = ADMDatasetV2(
        text=train_text,
        tokenizer=tokenizer,
        context_length=sequence_length,
        seed=42
    )

    val_dataset = ADMDatasetV2(
        text=val_text,
        tokenizer=tokenizer,
        context_length=sequence_length,
        seed=100
    )

    print("Training Tokens:", train_tokens)
    print("Validation Tokens:", val_tokens)
    print("Sequence Length:", sequence_length)

    model = ADMLanguageModelV2(
        vocab_size=tokenizer.vocab_size
    )

    model.model_summary()

    criterion = ADMCrossEntropyLoss()

    optimizer = ADMAdamOptimizer(
        learning_rate=LEARNING_RATE,
        max_grad_norm=1.0
    )

    # Preserve tokenizer used by this model
    shutil.copy2(
        TOKENIZER_PATH,
        CHECKPOINT_DIR / "bpe_tokenizer.json"
    )

    metadata = {
        "model_name": "ADM-LLM",
        "version": "0.2.0",
        "vocab_size": tokenizer.vocab_size,
        "embedding_dim": model.config.EMBEDDING_DIM,
        "num_layers": model.config.NUM_LAYERS,
        "num_heads": model.config.NUM_HEADS,
        "ff_dim": model.config.FF_DIM,
        "context_length": model.config.CONTEXT_LENGTH,
        "training_sequence_length": sequence_length,
        "parameters": model.parameter_count(),
        "training_steps": TRAINING_STEPS
    }

    (CHECKPOINT_DIR / "model_config.json").write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8"
    )

    initial_val_loss = evaluate(
        model,
        val_dataset,
        criterion
    )

    best_val_loss = initial_val_loss

    best_step = 0

    print(
        "Initial Validation Loss:",
        round(initial_val_loss, 6)
    )

    save_model(
        model,
        CHECKPOINT_DIR / "adm_llm_v2_best.npz"
    )

    start_time = time.perf_counter()

    running_losses = []

    log_path = CHECKPOINT_DIR / "training_log.csv"

    print("\nTRAINING STARTED\n")

    with log_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as log_file:

        writer = csv.writer(log_file)

        writer.writerow([
            "step",
            "training_loss",
            "validation_loss",
            "perplexity",
            "gradient_norm",
            "elapsed_seconds"
        ])

        for step in range(1, TRAINING_STEPS + 1):

            X, Y = train_dataset.get_batch(
                BATCH_SIZE
            )

            model.zero_grad()

            # Forward propagation
            logits, _ = model.forward(X)

            loss = criterion.forward(logits, Y)

            if not np.isfinite(loss):
                raise FloatingPointError(
                    f"Invalid loss at step {step}"
                )

            # Backpropagation
            model.backward(
                criterion.backward()
            )

            # Update parameters
            optimizer_info = optimizer.step(model)

            running_losses.append(float(loss))

            if step == 1 or step % EVAL_INTERVAL == 0:

                train_loss = float(
                    np.mean(running_losses)
                )

                running_losses.clear()

                val_loss = evaluate(
                    model,
                    val_dataset,
                    criterion
                )

                if not np.isfinite(val_loss):
                    raise FloatingPointError(
                        "Invalid validation loss"
                    )

                perplexity = np.exp(
                    min(val_loss, 100)
                )

                elapsed = (
                    time.perf_counter() - start_time
                )

                print(
                    f"Step {step:04d}/{TRAINING_STEPS} | "
                    f"Train: {train_loss:.4f} | "
                    f"Val: {val_loss:.4f} | "
                    f"PPL: {perplexity:.2f} | "
                    f"Time: {elapsed:.2f}s"
                )

                writer.writerow([
                    step,
                    train_loss,
                    val_loss,
                    float(perplexity),
                    optimizer_info["gradient_norm"],
                    elapsed
                ])

                log_file.flush()

                if val_loss < best_val_loss:

                    best_val_loss = val_loss

                    best_step = step

                    save_model(
                        model,
                        CHECKPOINT_DIR /
                        "adm_llm_v2_best.npz"
                    )

    # Save final trained model
    save_model(
        model,
        CHECKPOINT_DIR / "adm_llm_v2_final.npz"
    )

    total_time = time.perf_counter() - start_time

    print("\n" + "=" * 60)
    print("ADM-LLM TRAINING COMPLETED")
    print("=" * 60)

    print("Total Parameters:", model.parameter_count())

    print("Training Steps:", TRAINING_STEPS)

    print(
        "Initial Validation Loss:",
        round(initial_val_loss, 6)
    )

    print(
        "Best Validation Loss:",
        round(best_val_loss, 6)
    )

    print("Best Checkpoint Step:", best_step)

    print(
        "Total Training Time:",
        round(total_time, 2),
        "seconds"
    )

    print(
        "Average Seconds Per Step:",
        round(total_time / TRAINING_STEPS, 4)
    )

    print(
        "Estimated 5000-Step Duration:",
        round(
            total_time / TRAINING_STEPS * 5000 / 60,
            2
        ),
        "minutes"
    )

    print("Checkpoint Directory:", CHECKPOINT_DIR)


if __name__ == "__main__":
    main()