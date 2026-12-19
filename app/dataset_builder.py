import re
import json
import unicodedata

from pathlib import Path
from collections import Counter


class ADMDatasetBuilder:

    def __init__(self):

        self.documents = []
        self.qa_pairs = []
        self.seen = set()

    def clean_text(self, text):

        text = unicodedata.normalize("NFKC", text)

        replacements = {
            "\u2018": "'",
            "\u2019": "'",
            "\u201c": '"',
            "\u201d": '"',
            "\u2013": "-",
            "\u2014": "-"
        }

        for old, new in replacements.items():
            text = text.replace(old, new)

        text = text.replace("\r\n", "\n")
        text = text.replace("\r", "\n")
        text = text.replace("\t", " ")

        text = "".join(
            char for char in text
            if char.isprintable() or char == "\n"
        )

        text = re.sub(r" +", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)

        return text.strip()

    def add_document(self, text):

        text = self.clean_text(text)

        if not text or text in self.seen:
            return False

        self.seen.add(text)
        self.documents.append(text)

        return True

    def load_knowledge(self, directory):

        directory = Path(directory)

        count = 0

        for filepath in sorted(directory.rglob("*.txt")):

            text = filepath.read_text(
                encoding="utf-8-sig"
            )

            if self.add_document(text):

                count += 1

                print("Loaded:", filepath.name)

        return count

    def load_instructions(self, directory):

        directory = Path(directory)

        seen_pairs = {
            (record["question"], record["answer"])
            for record in self.qa_pairs
        }

        for filepath in sorted(directory.rglob("*.json")):

            with filepath.open(
                "r",
                encoding="utf-8-sig"
            ) as file:

                records = json.load(file)

            for record in records:

                question = self.clean_text(
                    record["question"]
                )

                answer = self.clean_text(
                    record["answer"]
                )

                if not question or not answer:
                    continue

                pair = (question, answer)

                if pair in seen_pairs:
                    continue

                seen_pairs.add(pair)

                self.qa_pairs.append({
                    "question": question,
                    "answer": answer
                })

            print("Instructions loaded:", filepath.name)

        return len(self.qa_pairs)

    def build_corpus(self):

        sections = list(self.documents)

        for record in self.qa_pairs:

            conversation = (
                f"User: {record['question']}\n"
                f"Assistant: {record['answer']}\n"
                f"END"
            )

            sections.append(conversation)

        return "\n\n".join(sections) + "\n"

    def statistics(self, corpus):

        words = re.findall(
            r"\b\w+\b",
            corpus.lower()
        )

        word_frequency = Counter(words)

        return {
            "documents": len(self.documents),
            "qa_pairs": len(self.qa_pairs),
            "characters": len(corpus),
            "words": len(words),
            "unique_words": len(word_frequency),
            "vocabulary_size": len(set(corpus)),
            "character_vocabulary": sorted(set(corpus)),
            "most_common_words": word_frequency.most_common(20)
        }

    def save(self, corpus, output_path):

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        output_path.write_text(
            corpus,
            encoding="utf-8"
        )

        print("Dataset saved:", output_path)

    def save_report(self, corpus, report_path):

        report_path = Path(report_path)

        report_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        report = self.statistics(corpus)

        with report_path.open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                report,
                file,
                indent=4,
                ensure_ascii=False
            )

        print("Report saved:", report_path)