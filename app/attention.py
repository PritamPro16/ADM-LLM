import numpy as np


class ADMSelfAttention:

    def __init__(self, embedding_dim, seed=42):

        self.embedding_dim = embedding_dim

        rng = np.random.default_rng(seed)

        # Query weights
        self.Wq = rng.normal(
            0, 0.02,
            (embedding_dim, embedding_dim)
        ).astype(np.float32)

        # Key weights
        self.Wk = rng.normal(
            0, 0.02,
            (embedding_dim, embedding_dim)
        ).astype(np.float32)

        # Value weights
        self.Wv = rng.normal(
            0, 0.02,
            (embedding_dim, embedding_dim)
        ).astype(np.float32)

    def softmax(self, x):

        x = x - np.max(
            x, axis=-1, keepdims=True
        )

        exp_x = np.exp(x)

        return exp_x / np.sum(
            exp_x, axis=-1, keepdims=True
        )

    def forward(self, x):

        # Generate Query, Key and Value
        Q = x @ self.Wq
        K = x @ self.Wk
        V = x @ self.Wv

        # Calculate attention scores
        scores = (
            Q @ np.swapaxes(K, -1, -2)
        ) / np.sqrt(self.embedding_dim)

        sequence_length = x.shape[-2]

        # Create causal mask
        mask = np.triu(
            np.ones(
                (sequence_length, sequence_length),
                dtype=bool
            ),
            k=1
        )

        # Block future tokens
        scores = np.where(
            mask, -np.inf, scores
        )

        # Convert scores into probabilities
        attention_weights = self.softmax(scores)

        # Calculate final attention output
        output = attention_weights @ V

        return output, attention_weights

    def parameter_count(self):

        return (
            self.Wq.size
            + self.Wk.size
            + self.Wv.size
        )