import json
import numpy as np

from pathlib import Path

from app.model_v2 import ADMLanguageModelV2
from app.bpe_tokenizer import ADMBPETokenizer


class ADMCheckpointV2:

    @staticmethod
    def load(checkpoint_dir, model_type="best"):

        checkpoint_dir = Path(checkpoint_dir)

        if model_type not in ("best", "final"):
            raise ValueError("Invalid model type")

        model_path = (
            checkpoint_dir /
            f"adm_llm_v2_{model_type}.npz"
        )

        tokenizer_path = (
            checkpoint_dir / "bpe_tokenizer.json"
        )

        config_path = (
            checkpoint_dir / "model_config.json"
        )

        for path in [
            model_path,
            tokenizer_path,
            config_path
        ]:

            if not path.exists():
                raise FileNotFoundError(path)

        metadata = json.loads(
            config_path.read_text(encoding="utf-8")
        )

        tokenizer = ADMBPETokenizer()

        tokenizer.load(tokenizer_path)

        model = ADMLanguageModelV2(
            vocab_size=tokenizer.vocab_size
        )

        expected_config = {
            "vocab_size": tokenizer.vocab_size,
            "embedding_dim": model.config.EMBEDDING_DIM,
            "num_layers": model.config.NUM_LAYERS,
            "num_heads": model.config.NUM_HEADS,
            "ff_dim": model.config.FF_DIM,
            "context_length": model.config.CONTEXT_LENGTH
        }

        for key, value in expected_config.items():

            if metadata.get(key) != value:
                raise ValueError(
                    f"Configuration mismatch: {key}"
                )

        parameters = {
            name: param
            for name, param, _
            in model.named_parameters()
        }

        with np.load(
            model_path,
            allow_pickle=False
        ) as weights:

            if set(weights.files) != set(parameters):
                raise ValueError(
                    "Checkpoint parameter mismatch"
                )

            for name, param in parameters.items():

                saved = weights[name]

                if saved.shape != param.shape:
                    raise ValueError(
                        f"Shape mismatch: {name}"
                    )

                if not np.isfinite(saved).all():
                    raise ValueError(
                        f"Invalid weights: {name}"
                    )

                param[...] = saved

        print("MODEL LOADED SUCCESSFULLY")
        print("Checkpoint:", model_path.name)
        print("Vocabulary:", tokenizer.vocab_size)
        print("Parameters:", model.parameter_count())

        return model, tokenizer, metadata