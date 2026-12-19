import numpy as np

from app.tokenizer import ADMTokenizer
from app.model import ADMLanguageModel


# Load tokenizer
tokenizer = ADMTokenizer()

tokenizer.load(
    "data/processed/tokenizer.json"
)

# Initialize language model
model = ADMLanguageModel(
    vocab_size=tokenizer.vocab_size
)

# Prepare input
text = "Artificial intelligence"

token_ids = tokenizer.encode(text)

# Forward pass
logits, attention_weights = model.forward(
    token_ids
)

print("===== ADM-LLM MODEL TEST =====")

print("Model Name:", model.config.MODEL_NAME)

print("Version:", model.config.VERSION)

print("Vocabulary Size:", tokenizer.vocab_size)

print("Input Text:", text)

print("Input Tokens:", len(token_ids))

print("Transformer Layers:", len(model.blocks))

print("Logits Shape:", logits.shape)

print("Total Parameters:", model.parameter_count())

# Next-token prediction
next_token, probabilities = (
    model.predict_next_token(token_ids)
)

predicted_character = tokenizer.decode(
    [int(next_token)]
)

print("Predicted Token ID:", next_token)

print("Predicted Character:", repr(predicted_character))

print(
    "Prediction Probability:",
    round(float(np.max(probabilities)), 4)
)

# Validate output dimensions
assert logits.shape == (
    len(token_ids),
    tokenizer.vocab_size
)

# Validate probabilities
assert np.allclose(
    probabilities.sum(),
    1.0
)

# Validate numerical stability
assert np.isfinite(logits).all()

# Validate transformer layers
assert len(attention_weights) == (
    model.config.NUM_LAYERS
)

# Validate batch processing
batch = np.array([
    token_ids,
    token_ids
])

batch_logits, _ = model.forward(batch)

assert batch_logits.shape == (
    2,
    len(token_ids),
    tokenizer.vocab_size
)

# Verify causal prediction
modified = token_ids.copy()

modified[-1] = (
    modified[-1] + 1
) % tokenizer.vocab_size

modified_logits, _ = model.forward(modified)

assert np.allclose(
    logits[:-1],
    modified_logits[:-1],
    atol=1e-5
)

print("Output Dimensions: PASSED")
print("Probability Validation: PASSED")
print("Numerical Stability: PASSED")
print("Batch Processing: PASSED")
print("Causal Prediction: PASSED")

print("ADM-LLM MODEL TEST PASSED")