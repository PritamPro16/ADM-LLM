import os
import time
import csv
import numpy as np

from app.config import ADMConfig
from app.tokenizer import ADMTokenizer
from app.dataset import ADMDataset
from app.model import ADMLanguageModel
from app.loss import ADMCrossEntropyLoss
from app.optimizer import ADMAdamOptimizer


# =====================================
# TRAINING CONFIGURATION
# =====================================

TRAINING_STEPS = 500
BATCH_SIZE = 4
SEQUENCE_LENGTH = 64
LEARNING_RATE = 0.001
EVAL_INTERVAL = 25
EVAL_BATCHES = 5

DATA_PATH = "data/raw/training_data.txt"
TOKENIZER_PATH = "data/processed/tokenizer.json"
MODEL_PATH = "checkpoints/adm_llm_v1.npz"
LOG_PATH = "checkpoints/training_log.csv"


def evaluate(model, dataset, criterion):

    losses = []

    for _ in range(EVAL_BATCHES):

        x, y = dataset.get_batch(
            batch_size=BATCH_SIZE
        )

        logits, _ = model.forward(x)

        loss = criterion.forward(logits, y)

        losses.append(loss)

    return float(np.mean(losses))


def save_model(model, path):

    weights = {
        name: param.copy()
        for name, param, _
        in model.named_parameters()
    }

    np.savez_compressed(path, **weights)

    print(f"Model saved: {path}")


def format_time(seconds):

    seconds = int(seconds)

    hours, remainder = divmod(seconds, 3600)

    minutes, seconds = divmod(remainder, 60)

    return (
        f"{hours:02d}:"
        f"{minutes:02d}:"
        f"{seconds:02d}"
    )


def main():

    os.makedirs("checkpoints", exist_ok=True)

    os.makedirs("data/processed", exist_ok=True)

    print("=" * 55)
    print("ADM-LLM TRAINING ENGINE")
    print("Developed by Pritam Das")
    print("Alwaysdigimedia LLP")
    print("=" * 55)

    # =================================
    # LOAD TRAINING DATA
    # =================================

    with open(
        DATA_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        text = file.read()

    if len(text) < 150:

        raise ValueError(
            "Training dataset is too small. "
            "Please add more training text."
        )

    print("Dataset Characters:", len(text))

    # =================================
    # INITIALIZE TOKENIZER
    # =================================

    tokenizer = ADMTokenizer()

    tokenizer.fit(text)

    tokenizer.save(TOKENIZER_PATH)

    print("Vocabulary Size:", tokenizer.vocab_size)

    # =================================
    # TRAIN / VALIDATION SPLIT
    # =================================

    split_index = int(len(text) * 0.9)

    train_text = text[:split_index]

    val_text = text[split_index:]

    sequence_length = min(
        SEQUENCE_LENGTH,
        len(train_text) - 1,
        len(val_text) - 1,
        ADMConfig.CONTEXT_LENGTH
    )

    train_dataset = ADMDataset(
        text=train_text,
        tokenizer=tokenizer,
        context_length=sequence_length,
        seed=42
    )

    val_dataset = ADMDataset(
        text=val_text,
        tokenizer=tokenizer,
        context_length=sequence_length,
        seed=100
    )

    print("Training Tokens:", len(train_text))

    print("Validation Tokens:", len(val_text))

    print("Sequence Length:", sequence_length)

    # =================================
    # INITIALIZE MODEL
    # =================================

    model = ADMLanguageModel(
        vocab_size=tokenizer.vocab_size
    )

    criterion = ADMCrossEntropyLoss()

    optimizer = ADMAdamOptimizer(
        learning_rate=LEARNING_RATE,
        max_grad_norm=1.0
    )

    print("Total Parameters:", model.parameter_count())

    print("Training Steps:", TRAINING_STEPS)

    print("Batch Size:", BATCH_SIZE)

    print("Learning Rate:", LEARNING_RATE)

    print("Device: CPU")

    # =================================
    # INITIAL EVALUATION
    # =================================

    initial_val_loss = evaluate(
        model,
        val_dataset,
        criterion
    )

    print(
        "Initial Validation Loss:",
        round(initial_val_loss, 6)
    )

    print("\nTRAINING STARTED\n")

    start_time = time.time()

    running_losses = []

    best_val_loss = initial_val_loss

    # Save initial model as baseline
    save_model(model, MODEL_PATH)

    # =================================
    # TRAINING LOOP
    # =================================

    with open(
        LOG_PATH,
        "w",
        newline="",
        encoding="utf-8"
    ) as log_file:

        writer = csv.writer(log_file)

        writer.writerow([
            "step",
            "train_loss",
            "validation_loss",
            "perplexity",
            "gradient_norm",
            "elapsed_seconds"
        ])

        for step in range(
            1,
            TRAINING_STEPS + 1
        ):

            # Generate training batch
            x, y = train_dataset.get_batch(
                batch_size=BATCH_SIZE
            )

            # Reset gradients
            model.zero_grad()

            # Forward propagation
            logits, _ = model.forward(x)

            # Calculate training loss
            loss = criterion.forward(
                logits,
                y
            )

            if not np.isfinite(loss):

                raise FloatingPointError(
                    "Training loss became invalid"
                )

            # Backpropagation
            dlogits = criterion.backward()

            model.backward(dlogits)

            # Update model weights
            metrics = optimizer.step(model)

            running_losses.append(loss)

            # =========================
            # PERIODIC EVALUATION
            # =========================

            if (
                step % EVAL_INTERVAL == 0
                or step == TRAINING_STEPS
            ):

                avg_train_loss = float(
                    np.mean(running_losses)
                )

                running_losses.clear()

                # Fixed validation batches
                val_dataset.rng = (
                    np.random.default_rng(100)
                )

                val_loss = evaluate(
                    model,
                    val_dataset,
                    criterion
                )

                perplexity = float(
                    np.exp(min(val_loss, 100))
                )

                elapsed = time.time() - start_time

                remaining = (
                    elapsed / step
                ) * (TRAINING_STEPS - step)

                progress = (
                    step / TRAINING_STEPS
                ) * 100

                print(
                    f"Step {step:04d}/"
                    f"{TRAINING_STEPS} | "
                    f"Progress: {progress:.1f}% | "
                    f"Train Loss: "
                    f"{avg_train_loss:.4f} | "
                    f"Val Loss: {val_loss:.4f} | "
                    f"PPL: {perplexity:.2f} | "
                    f"ETA: {format_time(remaining)}"
                )

                writer.writerow([
                    step,
                    avg_train_loss,
                    val_loss,
                    perplexity,
                    metrics["gradient_norm"],
                    elapsed
                ])

                log_file.flush()

                # Save best model
                if val_loss < best_val_loss:

                    best_val_loss = val_loss

                    save_model(
                        model,
                        MODEL_PATH
                    )

    # Save final model separately
    save_model(
        model,
        "checkpoints/adm_llm_final.npz"
    )

    # =================================
    # TRAINING SUMMARY
    # =================================

    total_time = time.time() - start_time

    print("\n" + "=" * 55)

    print("ADM-LLM TRAINING COMPLETED")

    print("Total Steps:", TRAINING_STEPS)

    print(
        "Initial Validation Loss:",
        round(initial_val_loss, 6)
    )

    print(
        "Best Validation Loss:",
        round(best_val_loss, 6)
    )

    print(
        "Total Training Time:",
        format_time(total_time)
    )

    print("Best Model:", MODEL_PATH)

    print("Training Log:", LOG_PATH)

    print("=" * 55)


if __name__ == "__main__":

    main()