from app.multi_head_attention import ADMMultiHeadAttention
from app.layer_norm import ADMLayerNorm
from app.feed_forward import ADMFeedForward


class ADMTransformerBlock:

    def __init__(
        self,
        embedding_dim,
        num_heads,
        ff_dim,
        seed=42
    ):

        self.norm1 = ADMLayerNorm(
            embedding_dim
        )

        self.attention = ADMMultiHeadAttention(
            embedding_dim=embedding_dim,
            num_heads=num_heads,
            seed=seed
        )

        self.norm2 = ADMLayerNorm(
            embedding_dim
        )

        self.ffn = ADMFeedForward(
            embedding_dim=embedding_dim,
            ff_dim=ff_dim,
            seed=seed + 1
        )

    def forward(self, x):

        # First normalization
        normalized1 = self.norm1.forward(x)

        # Multi-head attention
        attention_output, attention_weights = (
            self.attention.forward(normalized1)
        )

        # First residual connection
        residual1 = x + attention_output

        # Second normalization
        normalized2 = self.norm2.forward(
            residual1
        )

        # Feed-forward network
        ffn_output = self.ffn.forward(
            normalized2
        )

        # Second residual connection
        output = residual1 + ffn_output

        return output, attention_weights

    def backward(self, dout):

        # Feed-forward backward
        dffn = self.ffn.backward(dout)

        # Second normalization backward
        dnorm2 = self.norm2.backward(dffn)

        # Second residual gradient
        dresidual1 = dout + dnorm2

        # Attention backward
        dattention = self.attention.backward(
            dresidual1
        )

        # First normalization backward
        dnorm1 = self.norm1.backward(
            dattention
        )

        # First residual gradient
        dx = dresidual1 + dnorm1

        return dx

    def parameter_count(self):

        return (
            self.norm1.parameter_count()
            + self.attention.parameter_count()
            + self.norm2.parameter_count()
            + self.ffn.parameter_count()
        )