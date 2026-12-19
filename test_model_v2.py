import numpy as np

from pathlib import Path

from app.bpe_tokenizer import ADMBPETokenizer
from app.model_v2 import ADMLanguageModelV2
from app.dataset_v2 import ADMDatasetV2
from app.loss import ADMCrossEntropyLoss
from app.optimizer import ADMAdamOptimizer


tokenizer = ADMBPETokenizer()

tokenizer.load(
    "data/processed/bpe_tokenizer.json"
)

text = Path(
    "data/processed/training_data_v2.txt"
).read_text(encoding="utf-8")

tokens = tokenizer.encode(text)

assert tokenizer.decode(tokens) == text

print("Dataset Characters:", len(text))
print("Dataset Tokens:", len(tokens))

if len(tokens) < 2:
    raise ValueError("Insufficient training tokens")

model = ADMLanguageModelV2(
    vocab_size=tokenizer.vocab_size
)

model.model_summary()

# Automatically adjust sequence length
# for the current small dataset.
context_length = min(32, len(tokens) - 1)

dataset = ADMDatasetV2(
    text=text,
    tokenizer=tokenizer,
    context_length=context_length
)

X, Y = dataset.get_batch(batch_size=2)

criterion = ADMCrossEntropyLoss()

optimizer = ADMAdamOptimizer(
    learning_rate=0.0005
)

logits, _ = model.forward(X)

assert logits.shape == (
    2,
    context_length,
    tokenizer.vocab_size
)

assert np.isfinite(logits).all()

assert np.array_equal(
    X[:, 1:], Y[:, :-1]
)

initial_loss = float(
    criterion.forward(logits, Y)
)

print("\nInput Shape:", X.shape)
print("Logits Shape:", logits.shape)
print("Initial Loss:", initial_loss)

print("\nTRAINING TEST")

for step in range(1, 11):

    model.zero_grad()

    logits, _ = model.forward(X)

    loss = criterion.forward(logits, Y)

    model.backward(
        criterion.backward()
    )

    for name, param, grad in model.named_parameters():

        assert param.shape == grad.shape, name
        assert np.isfinite(grad).all(), name

    optimizer.step(model)

    print(
        f"Step {step:02d} | Loss: {float(loss):.6f}"
    )

logits, _ = model.forward(X)

final_loss = float(
    criterion.forward(logits, Y)
)

print("\nInitial Loss:", initial_loss)
print("Final Loss:", final_loss)

assert np.isfinite(final_loss)
assert final_loss < initial_loss

print("\nALL ADM-LLM V2 TESTS PASSED")