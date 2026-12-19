import numpy as np

from app.config_v2 import ADMConfigV2
from app.model import ADMLanguageModel
from app.embeddings import ADMEmbedding
from app.transformer import ADMTransformerBlock
from app.layer_norm import ADMLayerNorm


class ADMLanguageModelV2(ADMLanguageModel):

    def __init__(self, vocab_size):

        self.config = ADMConfigV2
        self.vocab_size = vocab_size

        dim = self.config.EMBEDDING_DIM
        seed = self.config.SEED

        self.embedding = ADMEmbedding(
            vocab_size=vocab_size,
            embedding_dim=dim,
            context_length=self.config.CONTEXT_LENGTH,
            seed=seed
        )

        self.blocks = [
            ADMTransformerBlock(
                embedding_dim=dim,
                num_heads=self.config.NUM_HEADS,
                ff_dim=self.config.FF_DIM,
                seed=seed + 10 * (i + 1)
            )
            for i in range(self.config.NUM_LAYERS)
        ]

        self.final_norm = ADMLayerNorm(dim)

        rng = np.random.default_rng(seed + 1000)

        self.W_out = rng.normal(
            0,
            0.02,
            (dim, vocab_size)
        ).astype(np.float32)

        self.b_out = np.zeros(
            vocab_size,
            dtype=np.float32
        )

        self.dW_out = np.zeros_like(self.W_out)
        self.db_out = np.zeros_like(self.b_out)

    def model_summary(self):

        print("=" * 55)
        print("ADM-LLM MODEL SUMMARY")
        print("=" * 55)

        print("Model:", self.config.MODEL_NAME)
        print("Version:", self.config.VERSION)
        print("Vocabulary:", self.vocab_size)

        print(
            "Embedding Dimensions:",
            self.config.EMBEDDING_DIM
        )

        print("Transformer Layers:", len(self.blocks))

        print(
            "Attention Heads:",
            self.config.NUM_HEADS
        )

        print(
            "Context Length:",
            self.config.CONTEXT_LENGTH
        )

        print(
            "Total Parameters:",
            f"{self.parameter_count():,}"
        )

        print("=" * 55)