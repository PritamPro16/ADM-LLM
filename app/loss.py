import numpy as np


class ADMCrossEntropyLoss:

    def forward(self, logits, targets):

        vocab_size = logits.shape[-1]

        flat_logits = logits.reshape(
            -1, vocab_size
        )

        flat_targets = np.asarray(
            targets, dtype=np.int64
        ).reshape(-1)

        # Numerically stable log-softmax
        shifted = flat_logits - np.max(
            flat_logits,
            axis=-1,
            keepdims=True
        )

        exp_logits = np.exp(shifted)

        sum_exp = np.sum(
            exp_logits,
            axis=-1,
            keepdims=True
        )

        log_probs = shifted - np.log(sum_exp)

        probabilities = exp_logits / sum_exp

        # Select correct token probabilities
        correct_log_probs = log_probs[
            np.arange(len(flat_targets)),
            flat_targets
        ]

        # Calculate average loss
        loss = -np.mean(correct_log_probs)

        # Save values for backpropagation
        self.probabilities = probabilities
        self.targets = flat_targets
        self.original_shape = logits.shape

        return float(loss)

    def backward(self):

        gradients = self.probabilities.copy()

        gradients[
            np.arange(len(self.targets)),
            self.targets
        ] -= 1

        gradients /= len(self.targets)

        return gradients.reshape(
            self.original_shape
        )