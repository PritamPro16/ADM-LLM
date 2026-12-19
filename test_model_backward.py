import numpy as np

from app.model import ADMLanguageModel
from app.loss import ADMCrossEntropyLoss


rng = np.random.default_rng(42)

vocab_size = 50

# Initialize model
model = ADMLanguageModel(
    vocab_size=vocab_size
)

criterion = ADMCrossEntropyLoss()

# Create test token sequences
tokens = rng.integers(
    0,
    vocab_size,
    size=(2, 17)
)

# Input and next-token targets
x = tokens[:, :-1]
y = tokens[:, 1:]

# Reset gradients
model.zero_grad()

# Forward pass
logits, _ = model.forward(x)

# Calculate prediction loss
loss = criterion.forward(logits, y)

# Calculate loss gradients
dlogits = criterion.backward()

# Complete model backpropagation
model.backward(dlogits)

print("===== ADM-LLM FULL BACKWARD TEST =====")

print("Input Shape:", x.shape)

print("Target Shape:", y.shape)

print("Logits Shape:", logits.shape)

print("Initial Loss:", round(loss, 6))

print("Total Parameters:", model.parameter_count())

print("Gradient Norm:", model.gradient_norm())

print("\n===== PARAMETER VALIDATION =====")

tensor_count = 0
gradient_count = 0

for name, param, grad in model.named_parameters():

    assert param.shape == grad.shape, name

    assert np.isfinite(param).all(), name

    assert np.isfinite(grad).all(), name

    tensor_count += 1
    gradient_count += grad.size

    print(
        name,
        "| Shape:", param.shape,
        "| Gradient: PASSED"
    )

assert gradient_count == model.parameter_count()

assert model.gradient_norm() > 0

assert np.isfinite(loss)

print("\nParameter Tensors:", tensor_count)

print("Gradient Values:", gradient_count)

print("All Gradient Shapes: PASSED")

print("Numerical Stability: PASSED")

print("Parameter Coverage: PASSED")


# ===================================
# Test a small gradient descent update
# ===================================

learning_rate = 0.001

for name, param, grad in model.named_parameters():

    param -= learning_rate * grad

# Forward pass after weight update
new_logits, _ = model.forward(x)

new_loss = criterion.forward(
    new_logits,
    y
)

print("\n===== LEARNING TEST =====")

print("Loss Before Update:", round(loss, 6))

print("Loss After Update:", round(new_loss, 6))

print(
    "Loss Reduction:",
    round(loss - new_loss, 6)
)

assert new_loss < loss, (
    "Loss did not decrease"
)

print("Weight Update: PASSED")

print("Learning Test: PASSED")

# Validate gradient reset
model.zero_grad()

assert model.gradient_norm() == 0.0

print("Gradient Reset: PASSED")

print("\nFULL MODEL BACKPROPAGATION PASSED")