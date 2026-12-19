import numpy as np


class ADMLayerNorm:

    def __init__(self, embedding_dim, eps=1e-5):

        self.embedding_dim = embedding_dim
        self.eps = eps

        self.gamma = np.ones(
            embedding_dim, dtype=np.float32
        )

        self.beta = np.zeros(
            embedding_dim, dtype=np.float32
        )

        self.dgamma = np.zeros_like(self.gamma)
        self.dbeta = np.zeros_like(self.beta)

    def forward(self, x):

        mean = np.mean(
            x, axis=-1, keepdims=True
        )

        variance = np.var(
            x, axis=-1, keepdims=True
        )

        self.inv_std = 1.0 / np.sqrt(
            variance + self.eps
        )

        self.normalized = (
            (x - mean) * self.inv_std
        )

        return (
            self.gamma * self.normalized
            + self.beta
        )

    def backward(self, dout):

        # Calculate parameter gradients
        axes = tuple(range(dout.ndim - 1))

        self.dgamma = np.sum(
            dout * self.normalized,
            axis=axes
        )

        self.dbeta = np.sum(
            dout,
            axis=axes
        )

        # Gradient through scaling
        dx_hat = dout * self.gamma

        # Gradient through normalization
        dx = self.inv_std * (
            dx_hat
            - np.mean(
                dx_hat,
                axis=-1,
                keepdims=True
            )
            - self.normalized * np.mean(
                dx_hat * self.normalized,
                axis=-1,
                keepdims=True
            )
        )

        return dx

    def parameter_count(self):

        return self.gamma.size + self.beta.size