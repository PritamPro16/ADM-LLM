import json


class ADMTokenizer:

    def __init__(self):
        self.char_to_id = {}
        self.id_to_char = {}
        self.vocab_size = 0

    def fit(self, text):

        characters = sorted(set(text))

        self.char_to_id = {
            char: idx
            for idx, char in enumerate(characters)
        }

        self.id_to_char = {
            idx: char
            for char, idx in self.char_to_id.items()
        }

        self.vocab_size = len(characters)

    def encode(self, text):

        return [
            self.char_to_id[char]
            for char in text
        ]

    def decode(self, token_ids):

        return "".join(
            self.id_to_char[int(idx)]
            for idx in token_ids
        )

    def save(self, filepath):

        with open(filepath, "w", encoding="utf-8") as file:

            json.dump(
                self.char_to_id,
                file,
                ensure_ascii=False,
                indent=4
            )

    def load(self, filepath):

        with open(filepath, "r", encoding="utf-8") as file:

            self.char_to_id = json.load(file)

        self.id_to_char = {
            idx: char
            for char, idx in self.char_to_id.items()
        }

        self.vocab_size = len(self.char_to_id)