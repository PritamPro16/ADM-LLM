import numpy as np

from app.tokenizer import ADMTokenizer
from app.embeddings import ADMEmbedding
from app.attention import ADMSelfAttention
from app.config import ADMConfig


tokenizer = ADMTokenizer()

tokenizer.load(
    "data/processed/tokenizer.json"
)

embedding = ADMEmbedding(
    vocab_size=tokenizer.vocab_size,
    embedding_dim=ADMConfig.EMBEDDING_DIM,
    context_length=ADMConfig.CONTEXT_LENGTH
)

attention = ADMSelfAttention(
    embedding_dim=ADMConfig.EMBEDDING_DIM
)

text = "Artificial intelligence"

token_ids = tokenizer.encode(text)

x = embedding.forward(token_ids)

output, weights = attention.forward(x)

print("===== ADM-LLM ATTENTION TEST =====")

print("Input Text:", text)

print("Input Shape:", x.shape)

print("Attention Output Shape:", output.shape)

print("Attention Weights Shape:", weights.shape)

print(
    "Attention Parameters:",
    attention.parameter_count()
)

# Verify output dimensions
assert output.shape == x.shape

# Verify attention probabilities
assert np.allclose(
    weights.sum(axis=-1), 1.0
)

# Verify future tokens are blocked
assert np.allclose(
    np.triu(weights, k=1), 0
)

# Verify numerical stability
assert np.isfinite(output).all()

print("Causal Mask: PASSED")

print("Softmax Validation: PASSED")

print("SELF-ATTENTION TEST PASSED")