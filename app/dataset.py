import numpy as np


class ADMDataset:

    def __init__(
        self,
        text,
        tokenizer,
        context_length=128,
        seed=42
    ):

        self.tokenizer = tokenizer
        self.context_length = context_length

        self.tokens = np.array(
            tokenizer.encode(text),
            dtype=np.int64
        )

        self.rng = np.random.default_rng(seed)

        if len(self.tokens) <= context_length:
            raise ValueError(
                "Training dataset is too small"
            )

    def get_batch(self, batch_size=8):

        starts = self.rng.integers(
            0,
            len(self.tokens) - self.context_length,
            size=batch_size
        )

        x = np.stack([
            self.tokens[
                i:i + self.context_length
            ]
            for i in starts
        ])

        y = np.stack([
            self.tokens[
                i + 1:i + self.context_length + 1
            ]
            for i in starts
        ])

        return x, y

    def total_tokens(self):

        return len(self.tokens)