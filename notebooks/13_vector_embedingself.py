
import json
import re
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import chromadb

# -----------------------------------
# 1. Project paths and configuration
# -----------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "training_pairs.json"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "my_embedding_model.pt"
DB_PATH = BASE_DIR / "chroma_my_model"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

torch.manual_seed(42)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

EMBEDDING_DIM = 64
MAX_LENGTH = 24
EPOCHS = 100
LEARNING_RATE = 0.01
MARGIN = 0.3

print("Training device:", DEVICE)


# -----------------------------------
# 2. Load training data
# -----------------------------------

with open(DATA_PATH, "r", encoding="utf-8") as file:
    pairs = json.load(file)

if len(pairs) < 3:
    raise ValueError("Add at least 3 training pairs.")

# Hold out the final two pairs for evaluation
train_pairs = pairs[:-2]
test_pairs = pairs[-2:]


# -----------------------------------
# 3. Tokenizer and vocabulary
# -----------------------------------

def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


all_texts = []

for item in pairs:
    all_texts.extend([
        item["query"],
        item["positive"],
        item["negative"]
    ])

# Vocabulary is built from text, without using relevance labels
vocab = {"<PAD>": 0, "<UNK>": 1}

for text in all_texts:
    for word in tokenize(text):
        if word not in vocab:
            vocab[word] = len(vocab)

print("Vocabulary size:", len(vocab))


def text_to_ids(text):
    tokens = tokenize(text)[:MAX_LENGTH]
    ids = [vocab.get(token, vocab["<UNK>"]) for token in tokens]

    # Empty text gets one unknown token
    if not ids:
        ids = [vocab["<UNK>"]]

    # Padding
    ids += [vocab["<PAD>"]] * (MAX_LENGTH - len(ids))

    return ids


# -----------------------------------
# 4. Build our neural network
# -----------------------------------

class MyEmbeddingModel(nn.Module):

    def __init__(self, vocab_size, embedding_dim):
        super().__init__()

        self.word_embeddings = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=0
        )

        self.projection = nn.Linear(
            embedding_dim,
            embedding_dim
        )

    def forward(self, token_ids):
        # token_ids shape: (batch_size, sequence_length)
        word_vectors = self.word_embeddings(token_ids)

        # Ignore padding tokens during mean pooling
        mask = (token_ids != 0).unsqueeze(-1).float()

        summed = (word_vectors * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1)

        sentence_vectors = summed / counts

        # Learn a sentence-level representation
        output = self.projection(sentence_vectors)

        # Normalize vectors for cosine similarity
        return F.normalize(output, p=2, dim=1)

    def encode_texts(self, texts):
        ids = torch.tensor(
            [text_to_ids(text) for text in texts],
            dtype=torch.long,
            device=DEVICE
        )

        return self.forward(ids)


model = MyEmbeddingModel(
    vocab_size=len(vocab),
    embedding_dim=EMBEDDING_DIM
).to(DEVICE)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# -----------------------------------
# 5. Train with positive/negative pairs
# -----------------------------------

model.train()

for epoch in range(EPOCHS):
    total_loss = 0.0

    for item in train_pairs:
        query = item["query"]
        positive = item["positive"]
        negative = item["negative"]

        optimizer.zero_grad()

        query_vector = model.encode_texts([query])
        positive_vector = model.encode_texts([positive])
        negative_vector = model.encode_texts([negative])

        positive_similarity = F.cosine_similarity(
            query_vector, positive_vector
        )

        negative_similarity = F.cosine_similarity(
            query_vector, negative_vector
        )

        # Make positive similarity higher than negative similarity
        loss = F.relu(
            MARGIN
            - positive_similarity
            + negative_similarity
        ).mean()

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    if (epoch + 1) % 10 == 0:
        avg_loss = total_loss / len(train_pairs)
        print(
            f"Epoch {epoch + 1}/{EPOCHS}, "
            f"Loss: {avg_loss:.4f}"
        )


# -----------------------------------
# 6. Save model and vocabulary
# -----------------------------------

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "vocab": vocab,
        "embedding_dim": EMBEDDING_DIM,
        "max_length": MAX_LENGTH
    },
    MODEL_PATH
)

print("\nModel saved to:", MODEL_PATH)


# -----------------------------------
# 7. Evaluate retrieval on held-out queries
# -----------------------------------

# Candidate documents include positive and negative texts
corpus = list(dict.fromkeys(
    item["positive"] for item in pairs
) | set()) if False else list(dict.fromkeys(
    [item["positive"] for item in pairs]
    + [item["negative"] for item in pairs]
))

model.eval()

with torch.no_grad():
    corpus_vectors = model.encode_texts(corpus)

    hits = 0

    for item in test_pairs:
        query_vector = model.encode_texts([item["query"]])

        scores = F.cosine_similarity(
            query_vector,
            corpus_vectors
        )

        top_indices = torch.argsort(
            scores, descending=True
        )[:3].tolist()

        top_docs = [corpus[i] for i in top_indices]

        found = item["positive"] in top_docs
        hits += int(found)

        print("\nEvaluation query:", item["query"])
        print("Expected relevant document:", item["positive"])
        print("Top 3 results:", top_docs)
        print("Relevant document found:", found)

    recall_at_3 = hits / len(test_pairs)
    print(f"\nRecall@3: {recall_at_3:.2%}")


# -----------------------------------
# 8. Store our own vectors in Chroma
# -----------------------------------

client = chromadb.PersistentClient(path=str(DB_PATH))

# Rebuild this demo collection each run
try:
    client.delete_collection("scratch_embeddings")
except Exception:
    pass

collection = client.create_collection(
    name="scratch_embeddings",
    metadata={"hnsw:space": "cosine"}
)

with torch.no_grad():
    corpus_vectors = model.encode_texts(corpus).cpu().tolist()

collection.add(
    ids=[f"doc_{i}" for i in range(len(corpus))],
    documents=corpus,
    embeddings=corpus_vectors
)

print("\nDocuments stored in Chroma:", collection.count())


# -----------------------------------
# 9. Semantic search
# -----------------------------------

query = "How can computers learn from examples?"

with torch.no_grad():
    query_vector = model.encode_texts([query]).cpu().tolist()

results = collection.query(
    query_embeddings=query_vector,
    n_results=3
)

print("\nSearch query:", query)
print("Retrieved documents:")

for doc in results["documents"][0]:
    print("-", doc)
