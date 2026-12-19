import numpy as np

from app.layer_norm import ADMLayerNorm
from app.feed_forward import ADMFeedForward


rng = np.random.default_rng(42)

x = rng.normal(
    0, 1, (2, 16, 64)
).astype(np.float32)


# Initialize components
norm = ADMLayerNorm(64)

ffn = ADMFeedForward(
    embedding_dim=64,
    ff_dim=256
)


# Forward pass
normalized = norm.forward(x)

output = ffn.forward(normalized)


# Simulate incoming gradients
dout = rng.normal(
    0, 1, output.shape
).astype(np.float32)


# Backward pass
dffn = ffn.backward(dout)

dx = norm.backward(dffn)


print("===== ADM-LLM BACKPROPAGATION =====")

print("Input Shape:", x.shape)

print("Output Shape:", output.shape)

print("Input Gradient Shape:", dx.shape)

print("W1 Gradient:", ffn.dW1.shape)

print("W2 Gradient:", ffn.dW2.shape)

print("Gamma Gradient:", norm.dgamma.shape)

print("Beta Gradient:", norm.dbeta.shape)


# Validate dimensions
assert dx.shape == x.shape

assert ffn.dW1.shape == ffn.W1.shape
assert ffn.dW2.shape == ffn.W2.shape

assert norm.dgamma.shape == norm.gamma.shape
assert norm.dbeta.shape == norm.beta.shape


# Validate numerical stability
for grad in [
    dx,
    ffn.dW1,
    ffn.dW2,
    ffn.db1,
    ffn.db2,
    norm.dgamma,
    norm.dbeta
]:

    assert np.isfinite(grad).all()


print("Gradient Dimensions: PASSED")
print("Numerical Stability: PASSED")


# Numerical gradient checking
# Use float64 for greater precision
x64 = x.astype(np.float64)

ffn.W1 = ffn.W1.astype(np.float64)
ffn.W2 = ffn.W2.astype(np.float64)

dout64 = dout.astype(np.float64)


def objective():

    return np.sum(
        ffn.forward(norm.forward(x64))
        * dout64
    )


# Calculate analytical gradients
objective()

analytical_dx = norm.backward(
    ffn.backward(dout64)
)

epsilon = 1e-5


def check_gradient(param, grad, index):

    original = param[index]

    param[index] = original + epsilon
    loss_plus = objective()

    param[index] = original - epsilon
    loss_minus = objective()

    param[index] = original

    numerical = (
        loss_plus - loss_minus
    ) / (2 * epsilon)

    analytical = grad[index]

    print("Numerical:", numerical)
    print("Analytical:", analytical)

    assert np.isclose(
        numerical,
        analytical,
        rtol=1e-3,
        atol=1e-5
    )


print("\nChecking W1 gradient:")
check_gradient(ffn.W1, ffn.dW1, (0, 0))

print("\nChecking W2 gradient:")
check_gradient(ffn.W2, ffn.dW2, (0, 0))

print("\nChecking input gradient:")
check_gradient(x64, analytical_dx, (0, 0, 0))

print("\nGRADIENT CHECK PASSED")

print("BACKPROPAGATION TEST PASSED")