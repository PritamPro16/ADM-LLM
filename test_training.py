import numpy as np

from app.tokenizer import ADMTokenizer
from app.dataset import ADMDataset
from app.model import ADMLanguageModel
from app.loss import ADMCrossEntropyLoss
from app.config import ADMConfig


# Load training data
with open(
    "data/raw/training_data.txt",
    "r",
    encoding="utf-8"
) as file:

    text = file.read()


# Load tokenizer
tokenizer = ADMTokenizer()

tokenizer.load(
    "data/processed/tokenizer.json"
)


# Initialize dataset
dataset = ADMDataset(
    text=text,
    tokenizer=tokenizer,
    context_length=ADMConfig.CONTEXT_LENGTH
)


# Initialize model
model = ADMLanguageModel(
    vocab_size=tokenizer.vocab_size
)


# Initialize loss function
criterion = ADMCrossEntropyLoss()


# Generate training batch
x, y = dataset.get_batch(
    batch_size=ADMConfig.BATCH_SIZE
)


# Model forward pass
logits, _ = model.forward(x)


# Calculate loss
loss = criterion.forward(logits, y)


# Calculate output gradients
gradients = criterion.backward()


print("===== ADM-LLM TRAINING TEST =====")

print("Total Tokens:", dataset.total_tokens())

print("Vocabulary Size:", tokenizer.vocab_size)

print("Input Batch Shape:", x.shape)

print("Target Batch Shape:", y.shape)

print("Logits Shape:", logits.shape)

print("Gradient Shape:", gradients.shape)

print("Initial Loss:", round(loss, 6))

print(
    "Uniform Prediction Baseline:",
    round(np.log(tokenizer.vocab_size), 6)
)

print(
    "Perplexity:",
    round(float(np.exp(loss)), 4)
)


# Validate input-target shifting
assert np.array_equal(
    x[:, 1:],
    y[:, :-1]
)

# Validate gradient dimensions
assert gradients.shape == logits.shape

# Validate numerical stability
assert np.isfinite(loss)
assert np.isfinite(gradients).all()

# Validate gradient calculation
assert np.allclose(
    gradients.sum(axis=-1),
    0,
    atol=1e-6
)

print("Dataset Batching: PASSED")
print("Target Shifting: PASSED")
print("Cross Entropy Loss: PASSED")
print("Output Gradients: PASSED")

print("TRAINING PIPELINE TEST PASSED")