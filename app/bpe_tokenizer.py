import json

from pathlib import Path
from collections import Counter


class ADMBPETokenizer:

    def __init__(self):

        # Base vocabulary: all 256 byte values
        self.vocab = {
            i: bytes([i])
            for i in range(256)
        }

        self.merges = {}

        self.vocab_size = 256

    @staticmethod
    def get_stats(token_ids):

        return Counter(
            zip(token_ids, token_ids[1:])
        )

    @staticmethod
    def merge_pair(token_ids, pair, new_id):

        result = []

        i = 0

        while i < len(token_ids):

            if (
                i < len(token_ids) - 1
                and token_ids[i] == pair[0]
                and token_ids[i + 1] == pair[1]
            ):

                result.append(new_id)

                i += 2

            else:

                result.append(token_ids[i])

                i += 1

        return result

    def fit(
        self,
        text,
        vocab_size=512,
        min_frequency=2
    ):

        if vocab_size < 256:

            raise ValueError(
                "Vocabulary must contain at least 256 tokens"
            )

        if not text:

            raise ValueError("Training text is empty")

        # Reset vocabulary
        self.vocab = {
            i: bytes([i])
            for i in range(256)
        }

        self.merges = {}

        # Convert Unicode text into UTF-8 bytes
        token_ids = list(
            text.encode("utf-8")
        )

        original_length = len(token_ids)

        num_merges = vocab_size - 256

        print("BPE TOKENIZER TRAINING STARTED")

        print("Original Bytes:", original_length)

        print("Target Vocabulary:", vocab_size)

        for i in range(num_merges):

            stats = self.get_stats(token_ids)

            if not stats:
                break

            # Select the most frequent pair
            pair, frequency = stats.most_common(1)[0]

            if frequency < min_frequency:
                break

            new_id = 256 + i

            # Merge the selected pair
            token_ids = self.merge_pair(
                token_ids,
                pair,
                new_id
            )

            # Store merge rule
            self.merges[pair] = new_id

            # Store byte representation
            self.vocab[new_id] = (
                self.vocab[pair[0]]
                + self.vocab[pair[1]]
            )

            if (
                (i + 1) % 25 == 0
                or i == num_merges - 1
            ):

                print(
                    f"Merge {i + 1}/{num_merges} | "
                    f"Frequency: {frequency} | "
                    f"Tokens: {len(token_ids)}"
                )

        self.vocab_size = len(self.vocab)

        compression = (
            1 - len(token_ids) / original_length
        ) * 100

        print("\nBPE TRAINING COMPLETED")

        print("Final Vocabulary:", self.vocab_size)

        print("Original Bytes:", original_length)

        print("Compressed Tokens:", len(token_ids))

        print(
            "Token Reduction:",
            round(compression, 2),
            "%"
        )

    def encode(self, text):

        token_ids = list(
            text.encode("utf-8")
        )

        while len(token_ids) >= 2:

            stats = self.get_stats(token_ids)

            # Find the earliest learned merge
            pair = min(
                stats,
                key=lambda p: self.merges.get(
                    p,
                    float("inf")
                )
            )

            if pair not in self.merges:
                break

            token_ids = self.merge_pair(
                token_ids,
                pair,
                self.merges[pair]
            )

        return token_ids

    def decode(self, token_ids):

        byte_data = b"".join(
            self.vocab[int(token_id)]
            for token_id in token_ids
        )

        return byte_data.decode(
            "utf-8",
            errors="replace"
        )

    def tokenize(self, text):

        token_ids = self.encode(text)

        return [
            self.vocab[token_id].decode(
                "utf-8",
                errors="replace"
            )
            for token_id in token_ids
        ]

    def save(self, filepath):

        filepath = Path(filepath)

        filepath.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        data = {
            "type": "byte_level_bpe",
            "vocab_size": self.vocab_size,
            "merges": [
                [pair[0], pair[1], token_id]
                for pair, token_id
                in self.merges.items()
            ]
        }

        filepath.write_text(
            json.dumps(data, indent=4),
            encoding="utf-8"
        )

        print("BPE tokenizer saved:", filepath)

    def load(self, filepath):

        filepath = Path(filepath)

        data = json.loads(
            filepath.read_text(
                encoding="utf-8"
            )
        )

        if data["type"] != "byte_level_bpe":

            raise ValueError(
                "Invalid BPE tokenizer format"
            )

        self.vocab = {
            i: bytes([i])
            for i in range(256)
        }

        self.merges = {}

        for first, second, token_id in data["merges"]:

            pair = (first, second)

            self.merges[pair] = token_id

            self.vocab[token_id] = (
                self.vocab[first]
                + self.vocab[second]
            )

        self.vocab_size = len(self.vocab)

        if self.vocab_size != data["vocab_size"]:

            raise ValueError(
                "Tokenizer vocabulary size mismatch"
            )