import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

KNOWLEDGE_DIR = BASE_DIR / "data/knowledge"
INSTRUCTION_DIR = BASE_DIR / "data/instructions"

KNOWLEDGE_DIR.mkdir(parents=True, exist_ok=True)
INSTRUCTION_DIR.mkdir(parents=True, exist_ok=True)

knowledge = {

    "artificial_intelligence": {
        "Artificial Intelligence":
            "Artificial intelligence enables machines to perform tasks that normally require human intelligence.",

        "Machine Learning":
            "Machine learning allows computers to learn patterns from data.",

        "Deep Learning":
            "Deep learning uses neural networks with multiple layers.",

        "Natural Language Processing":
            "Natural language processing helps computers process and generate human language.",

        "Transformer":
            "A transformer is a neural network architecture based on attention mechanisms.",

        "Tokenization":
            "Tokenization converts text into smaller units called tokens.",

        "Embedding":
            "An embedding represents a token as a numerical vector.",

        "Backpropagation":
            "Backpropagation calculates gradients used to update neural network parameters.",

        "Attention":
            "Attention allows a model to assign different importance to different input tokens."
    },

    "python": {
        "Python":
            "Python is a high-level general-purpose programming language.",

        "List":
            "A list is an ordered and mutable collection of elements.",

        "Tuple":
            "A tuple is an ordered and immutable collection.",

        "Dictionary":
            "A dictionary stores information using key-value pairs.",

        "Function":
            "A function is a reusable block of code.",

        "Class":
            "A class defines the structure and behavior of objects.",

        "Inheritance":
            "Inheritance allows a class to reuse behavior from another class.",

        "NumPy":
            "NumPy is a Python library for numerical computing.",

        "Pandas":
            "Pandas is a Python library for data manipulation and analysis."
    },

    "digital_marketing": {
        "Digital Marketing":
            "Digital marketing promotes products and services through digital channels.",

        "SEO":
            "Search engine optimization improves visibility in organic search results.",

        "CTR":
            "Click-through rate is the percentage of impressions that result in clicks.",

        "CPC":
            "Cost per click measures the average advertising cost of each click.",

        "ROAS":
            "Return on advertising spend measures revenue generated relative to advertising expenditure.",

        "Content Marketing":
            "Content marketing attracts audiences through useful and relevant content.",

        "YouTube Analytics":
            "YouTube Analytics provides information about video performance and audience behavior."
    },

    "adm_llm": {
        "ADM-LLM":
            "ADM-LLM is an experimental language model developed from scratch using NumPy.",

        "Developer":
            "ADM-LLM is developed by Pritam Das.",

        "Company":
            "ADM-LLM is a project of Alwaysdigimedia LLP.",

        "Architecture":
            "ADM-LLM uses a decoder-only transformer architecture.",

        "Tokenizer":
            "ADM-LLM version 0.2 uses byte-level BPE tokenization.",

        "Training":
            "ADM-LLM uses manual backpropagation and the Adam optimizer.",

        "Limitations":
            "ADM-LLM is an experimental model with limited training data and language capabilities."
    }
}

qa_pairs = []

for category, topics in knowledge.items():

    paragraphs = []

    for topic, description in topics.items():

        paragraphs.append(
            f"{topic}\n{description}"
        )

        qa_pairs.append({
            "question": f"Explain {topic}.",
            "answer": description
        })

    filepath = KNOWLEDGE_DIR / f"seed_{category}.txt"

    filepath.write_text(
        "\n\n".join(paragraphs),
        encoding="utf-8"
    )

    print("Created:", filepath.name)

qa_pairs.extend([
    {
        "question": "What is your name?",
        "answer": "My name is ADM-LLM."
    },
    {
        "question": "Who developed you?",
        "answer": "I was developed by Pritam Das."
    },
    {
        "question": "Which company developed ADM-LLM?",
        "answer": "Alwaysdigimedia LLP."
    },
    {
        "question": "Are you a pretrained model?",
        "answer": "No. ADM-LLM is trained from scratch."
    }
])

output_path = INSTRUCTION_DIR / "seed_qa_dataset.json"

output_path.write_text(
    json.dumps(
        qa_pairs,
        indent=4,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

print("\nKnowledge Categories:", len(knowledge))
print("Question Answer Pairs:", len(qa_pairs))

print("\nDATASET EXPANSION SUCCESSFUL")