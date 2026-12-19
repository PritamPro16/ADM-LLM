import numpy as np

from app.tokenizer import ADMTokenizer
from app.embeddings import ADMEmbedding
from app.transformer import ADMTransformerBlock
from app.config import ADMConfig


# Load tokenizer
tokenizer = ADMTokenizer()

tokenizer.load(
    "data/processed/tokenizer.json"
)

# Initialize embedding engine
embedding = ADMEmbedding(
    vocab_size=tokenizer.vocab_size,
    embedding_dim=ADMConfig.EMBEDDING_DIM,
    context_length=ADMConfig.CONTEXT_LENGTH
)

# Initialize transformer
transformer = ADMTransformerBlock(
    embedding_dim=ADMConfig.EMBEDDING_DIM,
    num_heads=ADMConfig.NUM_HEADS,
    ff_dim=ADMConfig.FF_DIM
)

# Input text
text = "Artificial intelligence"

token_ids = tokenizer.encode(text)

x = embedding.forward(token_ids)

# Transformer forward pass
output, attention_weights = transformer.forward(x)

print("===== ADM-LLM TRANSFORMER TEST =====")

print("Input Text:", text)

print("Input Shape:", x.shape)

print("Output Shape:", output.shape)

print(
    "Attention Shape:",
    attention_weights.shape
)

print(
    "Transformer Parameters:",
    transformer.parameter_count()
)

# Test output dimensions
assert output.shape == x.shape

# Test numerical stability
assert np.isfinite(output).all()

# Test causal masking
assert np.allclose(
    np.triu(attention_weights, k=1),
    0
)

# Test batch processing
batch = np.stack([x, x])

batch_output, _ = transformer.forward(batch)

assert batch_output.shape == (
    2,
    len(token_ids),
    ADMConfig.EMBEDDING_DIM
)

# Test that future inputs cannot affect earlier outputs
modified = x.copy()
modified[-1] += 1.0 * np.arange(x.shape[-1])

modified_output, _ = transformer.forward(modified)

assert np.allclose(
    output[:-1],
    modified_output[:-1],
    atol=1e-6
)

print("Output Dimensions: PASSED")
print("Numerical Stability: PASSED")
print("Causal Mask: PASSED")
print("Batch Processing: PASSED")
print("Future Token Isolation: PASSED")

print("TRANSFORMER TEST PASSED")