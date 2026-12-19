import numpy as np


class ADMDatasetV2:

    def __init__(
        self,
        text,
        tokenizer,
        context_length=64,
        seed=42
    ):

        self.tokenizer = tokenizer
        self.context_length = context_length

        self.rng = np.random.default_rng(seed)

        self.tokens = np.array(
            tokenizer.encode(text),
            dtype=np.int64
        )

        if context_length < 1:
            raise ValueError(
                "Context length must be positive"
            )

        if len(self.tokens) <= context_length:
            raise ValueError(
                f"Dataset contains only {len(self.tokens)} "
                f"tokens. Context length: {context_length}"
            )

        if (
            np.any(self.tokens < 0)
            or np.any(self.tokens >= tokenizer.vocab_size)
        ):
            raise ValueError("Invalid token IDs")

    def get_batch(self, batch_size=4):

        max_start = (
            len(self.tokens) - self.context_length
        )

        starts = self.rng.integers(
            0,
            max_start,
            size=batch_size
        )

        X = np.stack([
            self.tokens[
                start:
                start + self.context_length
            ]
            for start in starts
        ])

        Y = np.stack([
            self.tokens[
                start + 1:
                start + self.context_length + 1
            ]
            for start in starts
        ])

        return X, Y

    def total_tokens(self):

        return len(self.tokens)

    def statistics(self):

        return {
            "total_tokens": len(self.tokens),
            "context_length": self.context_length,
            "unique_tokens": len(np.unique(self.tokens)),
            "vocabulary_size": self.tokenizer.vocab_size
        }