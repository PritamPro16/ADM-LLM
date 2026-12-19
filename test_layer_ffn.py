import numpy as np

from app.config import ADMConfig
from app.layer_norm import ADMLayerNorm
from app.feed_forward import ADMFeedForward


rng = np.random.default_rng(42)

x = rng.normal(
    0, 1,
    (23, ADMConfig.EMBEDDING_DIM)
).astype(np.float32)


layer_norm = ADMLayerNorm(
    embedding_dim=ADMConfig.EMBEDDING_DIM
)

ffn = ADMFeedForward(
    embedding_dim=ADMConfig.EMBEDDING_DIM,
    ff_dim=ADMConfig.FF_DIM
)


normalized = layer_norm.forward(x)

output = ffn.forward(normalized)


print("===== ADM-LLM LAYER TEST =====")

print("Input Shape:", x.shape)

print("Normalized Shape:", normalized.shape)

print(
    "Normalized Mean:",
    round(float(normalized.mean()), 6)
)

print(
    "Normalized Variance:",
    round(float(normalized.var()), 6)
)

print("FFN Output Shape:", output.shape)

print(
    "LayerNorm Parameters:",
    layer_norm.parameter_count()
)

print(
    "FFN Parameters:",
    ffn.parameter_count()
)

# Validate dimensions
assert normalized.shape == x.shape
assert output.shape == x.shape

# Validate normalization
assert np.allclose(
    normalized.mean(axis=-1),
    0,
    atol=1e-5
)

assert np.allclose(
    normalized.var(axis=-1),
    1,
    atol=1e-4
)

# Validate numerical stability
assert np.isfinite(output).all()

# Validate batch processing
batch = np.stack([x, x])

batch_output = ffn.forward(
    layer_norm.forward(batch)
)

assert batch_output.shape == (2, 23, 64)

print("Layer Normalization: PASSED")
print("Feed Forward Network: PASSED")
print("Batch Processing: PASSED")

print("ALL TESTS PASSED")