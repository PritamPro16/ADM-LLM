import time
import re
import urllib.request

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "data/corpus_v3"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BOOKS = {
    "alice_in_wonderland": 11,
    "pride_and_prejudice": 1342,
    "sherlock_holmes": 1661,
    "frankenstein": 84,
    "the_time_machine": 35,
    "the_jungle_book": 236,
    "treasure_island": 120
}


def clean_text(text):

    start = re.search(
        r"\*\*\* START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*",
        text,
        re.IGNORECASE | re.DOTALL
    )

    if start:
        text = text[start.end():]

    end = re.search(
        r"\*\*\* END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*",
        text,
        re.IGNORECASE | re.DOTALL
    )

    if end:
        text = text[:end.start()]

    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


total_characters = 0

print("=" * 60)
print("ADM-LLM DATA COLLECTION ENGINE")
print("=" * 60)

for name, book_id in BOOKS.items():

    file_path = OUTPUT_DIR / f"{name}.txt"

    try:

        if file_path.exists():

            text = file_path.read_text(
                encoding="utf-8"
            )

        else:

            url = (
                "https://www.gutenberg.org/"
                f"cache/epub/{book_id}/pg{book_id}.txt"
            )

            request = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "ADM-LLM-Research/0.3"
                }
            )

            with urllib.request.urlopen(
                request,
                timeout=60
            ) as response:

                text = response.read().decode(
                    "utf-8-sig"
                )

            text = clean_text(text)

            file_path.write_text(
                text,
                encoding="utf-8"
            )

            time.sleep(3)

        total_characters += len(text)

        print(
            f"SUCCESS: {name} | "
            f"{len(text):,} characters"
        )

    except Exception as error:

        print(f"FAILED: {name} | {error}")


print("=" * 60)

print(
    "TOTAL CHARACTERS:",
    f"{total_characters:,}"
)

print("DATA COLLECTION COMPLETED")