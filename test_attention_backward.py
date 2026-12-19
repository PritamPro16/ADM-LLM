import numpy as np

from app.multi_head_attention import (
    ADMMultiHeadAttention
)


rng = np.random.default_rng(42)

x = rng.normal(
    0, 1, (2, 8, 64)
).astype(np.float32)


attention = ADMMultiHeadAttention(
    embedding_dim=64,
    num_heads=4
)


# Forward pass
output, weights = attention.forward(x)


# Simulated incoming gradient
dout = rng.normal(
    0, 1, output.shape
).astype(np.float32)


# Backward pass
dx = attention.backward(dout)


print("===== ADM-LLM ATTENTION BACKWARD =====")

print("Input Shape:", x.shape)
print("Output Shape:", output.shape)
print("Attention Shape:", weights.shape)
print("Input Gradient:", dx.shape)

print("Wq Gradient:", attention.dWq.shape)
print("Wk Gradient:", attention.dWk.shape)
print("Wv Gradient:", attention.dWv.shape)
print("Wo Gradient:", attention.dWo.shape)


# Validate gradient shapes
assert dx.shape == x.shape

for name in ["Wq", "Wk", "Wv", "Wo"]:

    param = getattr(attention, name)

    grad = getattr(attention, "d" + name)

    assert grad.shape == param.shape
    assert np.isfinite(grad).all()


assert np.isfinite(dx).all()

print("Gradient Dimensions: PASSED")
print("Numerical Stability: PASSED")


# Test single-sequence processing
single_output, _ = attention.forward(x[0])

single_dx = attention.backward(dout[0])

assert single_output.shape == (8, 64)
assert single_dx.shape == (8, 64)

print("Single Sequence: PASSED")


# Test causal masking
attention.forward(x)

future_gradient = np.zeros_like(dout)

future_gradient[:, 0, :] = dout[:, 0, :]

causal_dx = attention.backward(
    future_gradient
)

assert np.allclose(
    causal_dx[:, 1:, :],
    0,
    atol=1e-7
)

print("Causal Gradient Isolation: PASSED")


# ==============================
# Numerical gradient checking
# ==============================

x64 = x.astype(np.float64)

dout64 = dout.astype(np.float64)

for name in ["Wq", "Wk", "Wv", "Wo"]:

    param = getattr(attention, name)

    setattr(
        attention,
        name,
        param.astype(np.float64)
    )


def objective():

    result, _ = attention.forward(x64)

    return np.sum(result * dout64)


objective()

analytical_dx = attention.backward(
    dout64
)


def check_gradient(param, grad, index):

    epsilon = 1e-5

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
        atol=1e-6
    )


for name in ["Wq", "Wk", "Wv", "Wo"]:

    print(f"\nChecking {name} gradient:")

    check_gradient(
        getattr(attention, name),
        getattr(attention, "d" + name),
        (0, 0)
    )


print("\nChecking input gradient:")

check_gradient(
    x64,
    analytical_dx,
    (0, 0, 0)
)


print("\nNUMERICAL GRADIENT CHECK PASSED")

print("ATTENTION BACKPROPAGATION TEST PASSED")