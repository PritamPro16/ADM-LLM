import os
import numpy as np

from app.model import ADMLanguageModel
from app.tokenizer import ADMTokenizer


class ADMCheckpoint:

    @staticmethod
    def save(model, filepath):

        directory = os.path.dirname(filepath)

        if directory:
            os.makedirs(directory, exist_ok=True)

        weights = {
            name: param.copy()
            for name, param, _
            in model.named_parameters()
        }

        np.savez_compressed(
            filepath,
            **weights
        )

        print("Checkpoint saved:", filepath)

    @staticmethod
    def load(
        model_path,
        tokenizer_path
    ):

        if not os.path.exists(model_path):

            raise FileNotFoundError(
                f"Model not found: {model_path}"
            )

        if not os.path.exists(tokenizer_path):

            raise FileNotFoundError(
                f"Tokenizer not found: {tokenizer_path}"
            )

        # Load tokenizer
        tokenizer = ADMTokenizer()

        tokenizer.load(tokenizer_path)

        # Initialize model architecture
        model = ADMLanguageModel(
            vocab_size=tokenizer.vocab_size
        )

        parameters = list(
            model.named_parameters()
        )

        # Load trained weights
        with np.load(
            model_path,
            allow_pickle=False
        ) as checkpoint:

            expected = {
                name
                for name, _, _ in parameters
            }

            available = set(checkpoint.files)

            if expected != available:

                raise ValueError(
                    "Checkpoint parameters do not "
                    "match the model architecture."
                )

            # Validate all weights
            for name, param, _ in parameters:

                saved_weight = checkpoint[name]

                if saved_weight.shape != param.shape:

                    raise ValueError(
                        f"Shape mismatch: {name}"
                    )

                if not np.isfinite(
                    saved_weight
                ).all():

                    raise ValueError(
                        f"Invalid weights: {name}"
                    )

            # Restore trained weights
            for name, param, _ in parameters:

                param[...] = checkpoint[name]

        print("Model loaded successfully")

        print(
            "Vocabulary Size:",
            tokenizer.vocab_size
        )

        print(
            "Total Parameters:",
            model.parameter_count()
        )

        return model, tokenizer