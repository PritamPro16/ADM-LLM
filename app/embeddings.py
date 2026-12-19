import numpy as np


class ADMEmbedding:

    def __init__(
        self,
        vocab_size,
        embedding_dim,
        context_length,
        seed=42
    ):

        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.context_length = context_length

        rng = np.random.default_rng(seed)

        # Token embeddings
        self.token_embeddings = rng.normal(
            0,
            0.02,
            (vocab_size, embedding_dim)
        ).astype(np.float32)

        # Positional embeddings
        self.position_embeddings = rng.normal(
            0,
            0.02,
            (context_length, embedding_dim)
        ).astype(np.float32)

        # Gradient storage
        self.dtoken_embeddings = np.zeros_like(
            self.token_embeddings
        )

        self.dposition_embeddings = np.zeros_like(
            self.position_embeddings
        )

    def forward(self, token_ids):

        token_ids = np.asarray(
            token_ids,
            dtype=np.int64
        )

        if token_ids.ndim not in (1, 2):
            raise ValueError(
                "Expected sequence or batch of sequences"
            )

        self.seq_len = token_ids.shape[-1]

        if self.seq_len == 0:
            raise ValueError("Empty token sequence")

        if self.seq_len > self.context_length:
            raise ValueError(
                "Context length exceeded"
            )

        if np.any(token_ids < 0) or np.any(
            token_ids >= self.vocab_size
        ):
            raise ValueError("Invalid token ID")

        # Cache token IDs for backward
        self.token_ids = token_ids.copy()

        # Lookup token embeddings
        token_vectors = self.token_embeddings[
            token_ids
        ]

        # Lookup positional embeddings
        position_vectors = self.position_embeddings[
            :self.seq_len
        ]

        return token_vectors + position_vectors

    def backward(self, dout):

        # Reset gradients
        self.dtoken_embeddings.fill(0)
        self.dposition_embeddings.fill(0)

        # Flatten token IDs
        flat_ids = self.token_ids.reshape(-1)

        # Flatten incoming gradients
        flat_gradients = dout.reshape(
            -1,
            self.embedding_dim
        )

        # Accumulate repeated token gradients
        np.add.at(
            self.dtoken_embeddings,
            flat_ids,
            flat_gradients
        )

        # Positional embedding gradients
        if dout.ndim == 3:

            self.dposition_embeddings[
                :self.seq_len
            ] = np.sum(dout, axis=0)

        else:

            self.dposition_embeddings[
                :self.seq_len
            ] = dout

        # Token IDs are discrete,
        # so no gradient is returned for them
        return None

    def parameter_count(self):

        return (
            self.token_embeddings.size
            + self.position_embeddings.size
        )