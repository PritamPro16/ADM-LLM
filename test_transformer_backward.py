import numpy as np

from app.embeddings import ADMEmbedding
from app.transformer import ADMTransformerBlock
from app.config import ADMConfig


rng = np.random.default_rng(42)

# Test vocabulary
vocab_size = 50

embedding = ADMEmbedding(
    vocab_size=vocab_size,
    embedding_dim=ADMConfig.EMBEDDING_DIM,
    context_length=ADMConfig.CONTEXT_LENGTH
)

transformer = ADMTransformerBlock(
    embedding_dim=ADMConfig.EMBEDDING_DIM,
    num_heads=ADMConfig.NUM_HEADS,
    ff_dim=ADMConfig.FF_DIM
)

# Create random input tokens
token_ids = rng.integers(
    0,
    vocab_size,
    size=(2, 16)
)

# Forward pass
x = embedding.forward(token_ids)

output, _ = transformer.forward(x)

# Simulated output gradient
dout = rng.normal(
    0,
    1,
    output.shape
).astype(np.float32)

# Transformer backward
dx = transformer.backward(dout)

# Embedding backward
embedding.backward(dx)

print("===== ADM-LLM BACKWARD TEST =====")

print("Token Shape:", token_ids.shape)

print("Embedding Shape:", x.shape)

print("Transformer Output:", output.shape)

print("Transformer Gradient:", dx.shape)

print(
    "Token Embedding Gradient:",
    embedding.dtoken_embeddings.shape
)

print(
    "Position Embedding Gradient:",
    embedding.dposition_embeddings.shape
)

# Validate gradient dimensions
assert dx.shape == x.shape

assert (
    embedding.dtoken_embeddings.shape
    == embedding.token_embeddings.shape
)

assert (
    embedding.dposition_embeddings.shape
    == embedding.position_embeddings.shape
)

# Validate numerical stability
assert np.isfinite(dx).all()

assert np.isfinite(
    embedding.dtoken_embeddings
).all()

assert np.isfinite(
    embedding.dposition_embeddings
).all()

# Validate unused positions
assert np.allclose(
    embedding.dposition_embeddings[16:],
    0
)

print("Transformer Backward: PASSED")
print("Embedding Backward: PASSED")
print("Numerical Stability: PASSED")
print("Unused Positions: PASSED")


# Test repeated tokens
repeated_ids = np.array([
    [1, 2, 1, 3]
])

repeated_output = embedding.forward(
    repeated_ids
)

embedding.backward(
    np.ones_like(repeated_output)
)

assert np.allclose(
    embedding.dtoken_embeddings[1],
    2
)

assert np.allclose(
    embedding.dtoken_embeddings[2],
    1
)

assert np.allclose(
    embedding.dtoken_embeddings[3],
    1
)

assert np.allclose(
    embedding.dtoken_embeddings[0],
    0
)

print("Repeated Token Gradients: PASSED")


# Numerical gradient checking
# Convert transformer parameters to float64
for norm in [
    transformer.norm1,
    transformer.norm2
]:
    norm.gamma = norm.gamma.astype(np.float64)
    norm.beta = norm.beta.astype(np.float64)

for name in ["Wq", "Wk", "Wv", "Wo"]:
    param = getattr(transformer.attention, name)

    setattr(
        transformer.attention,
        name,
        param.astype(np.float64)
    )

for name in ["W1", "W2", "b1", "b2"]:
    param = getattr(transformer.ffn, name)

    setattr(
        transformer.ffn,
        name,
        param.astype(np.float64)
    )

x64 = x.astype(np.float64)
dout64 = dout.astype(np.float64)


def objective():

    result, _ = transformer.forward(x64)

    return np.sum(result * dout64)


objective()

analytical = transformer.backward(dout64)

index = (0, 0, 0)
epsilon = 1e-6

original = x64[index]

x64[index] = original + epsilon
loss_plus = objective()

x64[index] = original - epsilon
loss_minus = objective()

x64[index] = original

numerical = (
    loss_plus - loss_minus
) / (2 * epsilon)

print("Numerical Gradient:", numerical)
print("Analytical Gradient:", analytical[index])

assert np.isclose(
    numerical,
    analytical[index],
    rtol=1e-3,
    atol=1e-5
)

print("Transformer Gradient Check: PASSED")

print("ALL BACKWARD TESTS PASSED")