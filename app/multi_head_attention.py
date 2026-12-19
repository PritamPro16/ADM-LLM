import numpy as np


class ADMMultiHeadAttention:

    def __init__(
        self,
        embedding_dim,
        num_heads,
        seed=42
    ):

        if embedding_dim % num_heads != 0:
            raise ValueError(
                "Embedding dimension must be divisible by heads"
            )

        self.embedding_dim = embedding_dim
        self.num_heads = num_heads

        self.head_dim = embedding_dim // num_heads

        self.scale = np.float32(
            np.sqrt(self.head_dim)
        )

        rng = np.random.default_rng(seed)

        shape = (embedding_dim, embedding_dim)

        # Trainable projection matrices
        self.Wq = rng.normal(
            0, 0.02, shape
        ).astype(np.float32)

        self.Wk = rng.normal(
            0, 0.02, shape
        ).astype(np.float32)

        self.Wv = rng.normal(
            0, 0.02, shape
        ).astype(np.float32)

        self.Wo = rng.normal(
            0, 0.02, shape
        ).astype(np.float32)

        # Gradient storage
        self.dWq = np.zeros_like(self.Wq)
        self.dWk = np.zeros_like(self.Wk)
        self.dWv = np.zeros_like(self.Wv)
        self.dWo = np.zeros_like(self.Wo)

    def softmax(self, x):

        shifted = x - np.max(
            x, axis=-1, keepdims=True
        )

        exp_x = np.exp(shifted)

        return exp_x / np.sum(
            exp_x,
            axis=-1,
            keepdims=True
        )

    def split_heads(self, x):

        batch_size, seq_len, _ = x.shape

        x = x.reshape(
            batch_size,
            seq_len,
            self.num_heads,
            self.head_dim
        )

        return x.transpose(0, 2, 1, 3)

    def combine_heads(self, x):

        batch_size, _, seq_len, _ = x.shape

        x = x.transpose(0, 2, 1, 3)

        return x.reshape(
            batch_size,
            seq_len,
            self.embedding_dim
        )

    def forward(self, x):

        self.single_input = x.ndim == 2

        if self.single_input:
            x = x[np.newaxis, ...]

        self.x = x

        seq_len = x.shape[1]

        # Query, Key and Value projections
        self.Q = self.split_heads(
            x @ self.Wq
        )

        self.K = self.split_heads(
            x @ self.Wk
        )

        self.V = self.split_heads(
            x @ self.Wv
        )

        # Scaled dot-product attention
        scores = (
            self.Q
            @ self.K.transpose(0, 1, 3, 2)
        ) / self.scale

        # Causal masking
        self.mask = np.triu(
            np.ones(
                (seq_len, seq_len),
                dtype=bool
            ),
            k=1
        )

        scores = np.where(
            self.mask,
            -np.inf,
            scores
        )

        # Attention probabilities
        self.attention_weights = self.softmax(
            scores
        )

        # Weighted values
        context = (
            self.attention_weights @ self.V
        )

        self.combined = self.combine_heads(
            context
        )

        # Output projection
        output = self.combined @ self.Wo

        if self.single_input:

            return (
                output[0],
                self.attention_weights[0]
            )

        return output, self.attention_weights

    def backward(self, dout):

        if self.single_input:
            dout = dout[np.newaxis, ...]

        D = self.embedding_dim

        # ==============================
        # 1. Output projection gradients
        # ==============================

        combined_flat = self.combined.reshape(
            -1, D
        )

        dout_flat = dout.reshape(-1, D)

        self.dWo = (
            combined_flat.T @ dout_flat
        )

        dcombined = dout @ self.Wo.T

        dcontext = self.split_heads(
            dcombined
        )

        # ==============================
        # 2. Attention context gradients
        # ==============================

        dweights = (
            dcontext
            @ self.V.transpose(0, 1, 3, 2)
        )

        dV = (
            self.attention_weights.transpose(
                0, 1, 3, 2
            )
            @ dcontext
        )

        # ==============================
        # 3. Softmax backward
        # ==============================

        weighted_sum = np.sum(
            dweights * self.attention_weights,
            axis=-1,
            keepdims=True
        )

        dscores = self.attention_weights * (
            dweights - weighted_sum
        )

        # Masked positions receive zero gradient
        dscores = np.where(
            self.mask,
            0.0,
            dscores
        )

        # ==============================
        # 4. Query and Key gradients
        # ==============================

        dQ = (
            dscores @ self.K
        ) / self.scale

        dK = (
            dscores.transpose(0, 1, 3, 2)
            @ self.Q
        ) / self.scale

        # ==============================
        # 5. Combine gradient heads
        # ==============================

        dQ = self.combine_heads(dQ)
        dK = self.combine_heads(dK)
        dV = self.combine_heads(dV)

        # ==============================
        # 6. Projection matrix gradients
        # ==============================

        x_flat = self.x.reshape(-1, D)

        self.dWq = (
            x_flat.T @ dQ.reshape(-1, D)
        )

        self.dWk = (
            x_flat.T @ dK.reshape(-1, D)
        )

        self.dWv = (
            x_flat.T @ dV.reshape(-1, D)
        )

        # ==============================
        # 7. Input gradients
        # ==============================

        dx = (
            dQ @ self.Wq.T
            + dK @ self.Wk.T
            + dV @ self.Wv.T
        )

        if self.single_input:
            return dx[0]

        return dx

    def parameter_count(self):

        return (
            self.Wq.size
            + self.Wk.size
            + self.Wv.size
            + self.Wo.size
        )