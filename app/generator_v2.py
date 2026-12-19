import numpy as np


class ADMTextGeneratorV2:

    def __init__(
        self,
        model,
        tokenizer,
        context_length,
        seed=42
    ):

        self.model = model
        self.tokenizer = tokenizer

        self.context_length = min(
            context_length,
            model.config.CONTEXT_LENGTH
        )

        if self.context_length < 1:
            raise ValueError("Invalid context length")

        self.rng = np.random.default_rng(seed)

    def softmax(self, logits):

        logits = logits - np.max(logits)

        exp_logits = np.exp(logits)

        return exp_logits / np.sum(exp_logits)

    def sample_token(
        self,
        logits,
        temperature=0.7,
        top_k=20
    ):

        logits = np.asarray(
            logits,
            dtype=np.float64
        ).copy()

        if not np.isfinite(logits).all():
            raise ValueError("Invalid logits")

        if temperature < 0:
            raise ValueError(
                "Temperature cannot be negative"
            )

        # Greedy decoding
        if temperature == 0:
            return int(np.argmax(logits))

        # Temperature scaling
        logits = logits / temperature

        # Top-K filtering
        if top_k is not None and top_k > 0:

            top_k = min(top_k, len(logits))

            indices = np.argsort(logits)[-top_k:]

            filtered = np.full_like(
                logits,
                -np.inf
            )

            filtered[indices] = logits[indices]

            logits = filtered

        probabilities = self.softmax(logits)

        return int(
            self.rng.choice(
                len(probabilities),
                p=probabilities
            )
        )

    def generate(
        self,
        prompt,
        max_new_tokens=100,
        temperature=0.7,
        top_k=20
    ):

        if not prompt.strip():
            raise ValueError("Prompt cannot be empty")

        if max_new_tokens < 0:
            raise ValueError("Invalid generation limit")

        token_ids = self.tokenizer.encode(prompt)

        for _ in range(max_new_tokens):

            context = token_ids[
                -self.context_length:
            ]

            X = np.array(
                context,
                dtype=np.int64
            )

            logits, _ = self.model.forward(X)

            next_token = self.sample_token(
                logits[-1],
                temperature=temperature,
                top_k=top_k
            )

            token_ids.append(next_token)

        return self.tokenizer.decode(token_ids)