from app.tokenizer import ADMTokenizer
from app.embeddings import ADMEmbedding
from app.config import ADMConfig


tokenizer = ADMTokenizer()

tokenizer.load(
    "data/processed/tokenizer.json"
)

embedding = ADMEmbedding(
    vocab_size=tokenizer.vocab_size,
    embedding_dim=ADMConfig.EMBEDDING_DIM,
    context_length=ADMConfig.CONTEXT_LENGTH
)

text = "Artificial intelligence"

token_ids = tokenizer.encode(text)

output = embedding.forward(token_ids)

print("===== ADM-LLM EMBEDDING TEST =====")

print("Input Text:", text)

print("Token IDs:", token_ids)

print("Vocabulary Size:", tokenizer.vocab_size)

print(
    "Token Embedding Shape:",
    embedding.token_embeddings.shape
)

print(
    "Position Embedding Shape:",
    embedding.position_embeddings.shape
)

print("Output Shape:", output.shape)

print(
    "Total Parameters:",
    embedding.parameter_count()
)

print("First Token Vector:")

print(output[0])

assert output.shape == (
    len(token_ids),
    ADMConfig.EMBEDDING_DIM
)

print("EMBEDDING TEST PASSED")