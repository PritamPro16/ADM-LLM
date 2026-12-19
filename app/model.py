import numpy as np

from app.config import ADMConfig
from app.embeddings import ADMEmbedding
from app.transformer import ADMTransformerBlock
from app.layer_norm import ADMLayerNorm


class ADMLanguageModel:

    def __init__(self, vocab_size):

        self.vocab_size = vocab_size
        self.config = ADMConfig

        rng = np.random.default_rng(
            self.config.SEED + 1000
        )

        # Token and positional embeddings
        self.embedding = ADMEmbedding(
            vocab_size=vocab_size,
            embedding_dim=self.config.EMBEDDING_DIM,
            context_length=self.config.CONTEXT_LENGTH,
            seed=self.config.SEED
        )

        # Transformer blocks
        self.blocks = []

        for i in range(self.config.NUM_LAYERS):

            block = ADMTransformerBlock(
                embedding_dim=self.config.EMBEDDING_DIM,
                num_heads=self.config.NUM_HEADS,
                ff_dim=self.config.FF_DIM,
                seed=self.config.SEED + 10 * (i + 1)
            )

            self.blocks.append(block)

        # Final layer normalization
        self.final_norm = ADMLayerNorm(
            self.config.EMBEDDING_DIM
        )

        # Vocabulary prediction layer
        self.W_out = rng.normal(
            0,
            0.02,
            (
                self.config.EMBEDDING_DIM,
                vocab_size
            )
        ).astype(np.float32)

        self.b_out = np.zeros(
            vocab_size,
            dtype=np.float32
        )

        # Output layer gradients
        self.dW_out = np.zeros_like(
            self.W_out
        )

        self.db_out = np.zeros_like(
            self.b_out
        )

    def forward(self, token_ids):

        # Embedding forward
        x = self.embedding.forward(token_ids)

        all_attention_weights = []

        # Transformer forward
        for block in self.blocks:

            x, attention_weights = block.forward(x)

            all_attention_weights.append(
                attention_weights
            )

        # Final normalization
        x = self.final_norm.forward(x)

        # Cache hidden states
        self.final_hidden = x

        # Vocabulary prediction
        logits = x @ self.W_out + self.b_out

        return logits, all_attention_weights

    def backward(self, dlogits):

        # Flatten batch and sequence dimensions
        hidden_flat = self.final_hidden.reshape(
            -1,
            self.config.EMBEDDING_DIM
        )

        dlogits_flat = dlogits.reshape(
            -1,
            self.vocab_size
        )

        # Output projection gradients
        self.dW_out = (
            hidden_flat.T @ dlogits_flat
        )

        self.db_out = np.sum(
            dlogits_flat,
            axis=0
        )

        # Hidden state gradients
        dx = dlogits @ self.W_out.T

        # Final normalization backward
        dx = self.final_norm.backward(dx)

        # Transformer backward in reverse order
        for block in reversed(self.blocks):

            dx = block.backward(dx)

        # Embedding backward
        self.embedding.backward(dx)

    def softmax(self, logits):

        shifted = logits - np.max(
            logits,
            axis=-1,
            keepdims=True
        )

        exp_logits = np.exp(shifted)

        return exp_logits / np.sum(
            exp_logits,
            axis=-1,
            keepdims=True
        )

    def predict_next_token(self, token_ids):

        logits, _ = self.forward(token_ids)

        last_logits = logits[..., -1, :]

        probabilities = self.softmax(
            last_logits
        )

        next_token = np.argmax(
            probabilities,
            axis=-1
        )

        return next_token, probabilities

    def named_parameters(self):

        # Embedding parameters
        yield (
            "embedding.token_embeddings",
            self.embedding.token_embeddings,
            self.embedding.dtoken_embeddings
        )

        yield (
            "embedding.position_embeddings",
            self.embedding.position_embeddings,
            self.embedding.dposition_embeddings
        )

        # Transformer parameters
        for i, block in enumerate(self.blocks):

            prefix = f"blocks.{i}"

            # Normalization parameters
            for norm_name in ["norm1", "norm2"]:

                norm = getattr(block, norm_name)

                for name in ["gamma", "beta"]:

                    yield (
                        f"{prefix}.{norm_name}.{name}",
                        getattr(norm, name),
                        getattr(norm, "d" + name)
                    )

            # Attention parameters
            for name in ["Wq", "Wk", "Wv", "Wo"]:

                yield (
                    f"{prefix}.attention.{name}",
                    getattr(block.attention, name),
                    getattr(block.attention, "d" + name)
                )

            # Feed-forward parameters
            for name in ["W1", "b1", "W2", "b2"]:

                yield (
                    f"{prefix}.ffn.{name}",
                    getattr(block.ffn, name),
                    getattr(block.ffn, "d" + name)
                )

        # Final normalization parameters
        yield (
            "final_norm.gamma",
            self.final_norm.gamma,
            self.final_norm.dgamma
        )

        yield (
            "final_norm.beta",
            self.final_norm.beta,
            self.final_norm.dbeta
        )

        # Output projection parameters
        yield (
            "W_out",
            self.W_out,
            self.dW_out
        )

        yield (
            "b_out",
            self.b_out,
            self.db_out
        )

    def parameter_count(self):

        return sum(
            param.size
            for _, param, _ in self.named_parameters()
        )

    def gradient_norm(self):

        total = 0.0

        for _, _, grad in self.named_parameters():

            total += np.sum(
                grad.astype(np.float64) ** 2
            )

        return float(np.sqrt(total))

    def zero_grad(self):

        for _, _, grad in self.named_parameters():

            grad.fill(0)