import numpy as np

from app.model import ADMLanguageModel
from app.loss import ADMCrossEntropyLoss
from app.optimizer import ADMAdamOptimizer


rng = np.random.default_rng(42)

vocab_size = 50

# Initialize model
model = ADMLanguageModel(
    vocab_size=vocab_size
)

criterion = ADMCrossEntropyLoss()

optimizer = ADMAdamOptimizer(
    learning_rate=0.001,
    max_grad_norm=1.0
)

# Create fixed training data
tokens = rng.integers(
    0,
    vocab_size,
    size=(2, 17)
)

x = tokens[:, :-1]
y = tokens[:, 1:]

# Initial prediction
logits, _ = model.forward(x)

initial_loss = criterion.forward(
    logits, y
)

print("===== ADM-LLM OPTIMIZER TEST =====")

print("Total Parameters:", model.parameter_count())

print("Initial Loss:", round(initial_loss, 6))

# Store original weights
original_weights = {
    name: param.copy()
    for name, param, _ in model.named_parameters()
}

# Training loop
loss_history = []

for step in range(1, 21):

    # Reset gradients
    model.zero_grad()

    # Forward propagation
    logits, _ = model.forward(x)

    # Calculate loss
    loss = criterion.forward(logits, y)

    # Backpropagation
    dlogits = criterion.backward()

    model.backward(dlogits)

    # Update model parameters
    metrics = optimizer.step(model)

    loss_history.append(loss)

    print(
        f"Step {step:02d} | "
        f"Loss: {loss:.6f} | "
        f"Gradient Norm: "
        f"{metrics['gradient_norm']:.4f} | "
        f"Clip: "
        f"{metrics['clipping_coefficient']:.4f}"
    )

    assert np.isfinite(loss)

    assert model.gradient_norm() <= 1.00001


# Final evaluation
logits, _ = model.forward(x)

final_loss = criterion.forward(
    logits, y
)

# Validate weight updates
changed_tensors = 0

for name, param, grad in model.named_parameters():

    assert np.isfinite(param).all()

    if not np.array_equal(
        param,
        original_weights[name]
    ):

        changed_tensors += 1


print("\n===== TRAINING RESULTS =====")

print("Initial Loss:", round(initial_loss, 6))

print("Final Loss:", round(final_loss, 6))

print(
    "Loss Reduction:",
    round(initial_loss - final_loss, 6)
)

print("Updated Tensors:", changed_tensors)

print("Optimizer Steps:", optimizer.t)

print("First Moment Tensors:", len(optimizer.m))

print("Second Moment Tensors:", len(optimizer.v))

# Validate learning
assert final_loss < initial_loss

assert changed_tensors > 0

assert optimizer.t == 20

assert len(optimizer.m) == len(original_weights)

assert len(optimizer.v) == len(original_weights)

print("\nAdam Optimization: PASSED")

print("Gradient Clipping: PASSED")

print("Weight Updates: PASSED")

print("Loss Reduction: PASSED")

print("Numerical Stability: PASSED")

print("\nADM-LLM OPTIMIZER TEST PASSED")