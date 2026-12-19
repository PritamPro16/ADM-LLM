import numpy as np


class ADMAdamOptimizer:

    def __init__(
        self,
        learning_rate=0.001,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        max_grad_norm=1.0
    ):

        self.learning_rate = learning_rate

        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps

        self.max_grad_norm = max_grad_norm

        # Training step counter
        self.t = 0

        # First moment storage
        self.m = {}

        # Second moment storage
        self.v = {}

    def clip_gradients(self, parameters):

        total_norm = 0.0

        for name, param, grad in parameters:

            if not np.isfinite(grad).all():

                raise FloatingPointError(
                    f"Invalid gradient: {name}"
                )

            total_norm += np.sum(
                grad.astype(np.float64) ** 2
            )

        total_norm = float(
            np.sqrt(total_norm)
        )

        # Calculate clipping coefficient
        clip_coef = min(
            1.0,
            self.max_grad_norm
            / (total_norm + 1e-12)
        )

        # Apply global gradient clipping
        if clip_coef < 1.0:

            for _, _, grad in parameters:

                grad *= clip_coef

        return total_norm, clip_coef

    def step(self, model):

        # Collect current parameters and gradients
        parameters = list(
            model.named_parameters()
        )

        # Gradient clipping
        grad_norm, clip_coef = (
            self.clip_gradients(parameters)
        )

        # Increment optimizer step
        self.t += 1

        for name, param, grad in parameters:

            # Initialize optimizer states
            if name not in self.m:

                self.m[name] = np.zeros_like(
                    param
                )

                self.v[name] = np.zeros_like(
                    param
                )

            # First moment update
            self.m[name] = (
                self.beta1 * self.m[name]
                + (1 - self.beta1) * grad
            )

            # Second moment update
            self.v[name] = (
                self.beta2 * self.v[name]
                + (1 - self.beta2) * grad**2
            )

            # Bias correction
            m_hat = self.m[name] / (
                1 - self.beta1**self.t
            )

            v_hat = self.v[name] / (
                1 - self.beta2**self.t
            )

            # Update model weights
            param -= (
                self.learning_rate
                * m_hat
                / (np.sqrt(v_hat) + self.eps)
            )

        return {
            "step": self.t,
            "gradient_norm": grad_norm,
            "clipping_coefficient": clip_coef,
            "learning_rate": self.learning_rate
        }

    def set_learning_rate(self, learning_rate):

        if learning_rate <= 0:

            raise ValueError(
                "Learning rate must be positive"
            )

        self.learning_rate = learning_rate

    def state_dict(self):

        return {
            "step": self.t,
            "learning_rate": self.learning_rate,
            "beta1": self.beta1,
            "beta2": self.beta2,
            "eps": self.eps,
            "max_grad_norm": self.max_grad_norm,
            "m": {
                name: value.copy()
                for name, value in self.m.items()
            },
            "v": {
                name: value.copy()
                for name, value in self.v.items()
            }
        }