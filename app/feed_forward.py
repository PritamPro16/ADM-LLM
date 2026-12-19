import numpy as np


class ADMFeedForward:

    def __init__(
        self,
        embedding_dim,
        ff_dim,
        seed=42
    ):

        self.embedding_dim = embedding_dim
        self.ff_dim = ff_dim

        rng = np.random.default_rng(seed)

        self.W1 = rng.normal(
            0, 0.02,
            (embedding_dim, ff_dim)
        ).astype(np.float32)

        self.b1 = np.zeros(
            ff_dim, dtype=np.float32
        )

        self.W2 = rng.normal(
            0, 0.02,
            (ff_dim, embedding_dim)
        ).astype(np.float32)

        self.b2 = np.zeros(
            embedding_dim, dtype=np.float32
        )

        # Gradient storage
        self.dW1 = np.zeros_like(self.W1)
        self.db1 = np.zeros_like(self.b1)

        self.dW2 = np.zeros_like(self.W2)
        self.db2 = np.zeros_like(self.b2)

    def gelu(self, x):

        return 0.5 * x * (
            1.0 + np.tanh(
                np.sqrt(2.0 / np.pi)
                * (x + 0.044715 * x**3)
            )
        )

    def gelu_derivative(self, x):

        c = np.sqrt(2.0 / np.pi)

        u = c * (
            x + 0.044715 * x**3
        )

        tanh_u = np.tanh(u)

        du = c * (
            1 + 3 * 0.044715 * x**2
        )

        return (
            0.5 * (1 + tanh_u)
            + 0.5 * x
            * (1 - tanh_u**2)
            * du
        )

    def forward(self, x):

        # Store input for backpropagation
        self.x = x

        self.hidden = (
            x @ self.W1 + self.b1
        )

        self.activated = self.gelu(
            self.hidden
        )

        output = (
            self.activated @ self.W2
            + self.b2
        )

        return output

    def backward(self, dout):

        original_shape = self.x.shape

        # Flatten batch and sequence dimensions
        x_flat = self.x.reshape(
            -1, self.embedding_dim
        )

        activated_flat = self.activated.reshape(
            -1, self.ff_dim
        )

        dout_flat = dout.reshape(
            -1, self.embedding_dim
        )

        # Second linear layer gradients
        self.dW2 = (
            activated_flat.T @ dout_flat
        )

        self.db2 = np.sum(
            dout_flat, axis=0
        )

        dactivated = (
            dout_flat @ self.W2.T
        )

        # GELU gradients
        hidden_flat = self.hidden.reshape(
            -1, self.ff_dim
        )

        dhidden = (
            dactivated
            * self.gelu_derivative(hidden_flat)
        )

        # First linear layer gradients
        self.dW1 = x_flat.T @ dhidden

        self.db1 = np.sum(
            dhidden, axis=0
        )

        # Input gradients
        dx = dhidden @ self.W1.T

        return dx.reshape(original_shape)

    def parameter_count(self):

        return (
            self.W1.size
            + self.b1.size
            + self.W2.size
            + self.b2.size
        )