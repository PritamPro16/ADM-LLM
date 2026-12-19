import numpy as np

from app.config import ADMConfig


class ADMTextGenerator:

    def __init__(
        self,
        model,
        tokenizer,
        seed=42
    ):

        self.model = model
        self.tokenizer = tokenizer

        self.context_length = (
            ADMConfig.CONTEXT_LENGTH
        )

        self.rng = np.random.default_rng(seed)

    def softmax(self, logits):

        logits = logits - np.max(logits)

        exp_logits = np.exp(logits)

        return exp_logits / np.sum(
            exp_logits
        )

    def sample_token(
        self,
        logits,
        temperature=0.7,
        top_k=10
    ):

        logits = np.asarray(
            logits,
            dtype=np.float64
        ).copy()

        if not np.isfinite(logits).all():

            raise FloatingPointError(
                "Invalid prediction logits"
            )

        if temperature < 0:

            raise ValueError(
                "Temperature cannot be negative"
            )

        # Greedy prediction
        if temperature == 0:

            return int(np.argmax(logits))

        # Temperature scaling
        logits = logits / temperature

        # Top-k sampling
        if top_k is not None:

            top_k = max(
                1,
                min(int(top_k), len(logits))
            )

            top_indices = np.argsort(
                logits
            )[-top_k:]

            filtered_logits = np.full_like(
                logits,
                -np.inf
            )

            filtered_logits[top_indices] = (
                logits[top_indices]
            )

            logits = filtered_logits

        # Convert logits to probabilities
        probabilities = self.softmax(logits)

        # Random token sampling
        next_token = self.rng.choice(
            len(probabilities),
            p=probabilities
        )

        return int(next_token)

    def generate(
        self,
        prompt,
        max_new_tokens=150,
        temperature=0.7,
        top_k=10
    ):

        if not prompt:

            raise ValueError(
                "Prompt cannot be empty"
            )

        if max_new_tokens < 0:

            raise ValueError(
                "Token limit cannot be negative"
            )

        # Validate prompt characters
        unknown_characters = sorted({
            char
            for char in prompt
            if char not in self.tokenizer.char_to_id
        })

        if unknown_characters:

            raise ValueError(
                f"Unknown characters: "
                f"{unknown_characters}"
            )

        # Encode prompt
        token_ids = list(
            self.tokenizer.encode(prompt)
        )

        for _ in range(max_new_tokens):

            # Limit input to model context
            context = token_ids[
                -self.context_length:
            ]

            context = np.array(
                context,
                dtype=np.int64
            )

            # Model inference
            logits, _ = self.model.forward(
                context
            )

            # Last token prediction
            next_logits = logits[-1]

            # Sample next token
            next_token = self.sample_token(
                next_logits,
                temperature=temperature,
                top_k=top_k
            )

            # Append generated token
            token_ids.append(next_token)

        # Convert tokens back to text
        generated_text = self.tokenizer.decode(
            token_ids
        )

        return generated_text