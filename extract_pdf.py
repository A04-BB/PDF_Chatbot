from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer("all-MiniLM-L6-v2")
reader = PdfReader("project2-description.pdf")
full_text = ""
for page in reader.pages:
    full_text += page.extract_text()

print(f"Total characters extracted: {len(full_text)}")


def split_string(text, chunk_size=500, overlap=50):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]

        if chunk.strip():
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks

chunks = split_string(full_text)

embeddings = model.encode(chunks)

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

question = "what is this document about?"
question_embedding = model.encode(question)

scores = []
for i, chunk_embedding in enumerate(embeddings):
    score = cosine_similarity(question_embedding, chunk_embedding)
    scores.append((score, i))

scores.sort(reverse=True)
top_3 = scores[:3]

for score, index in top_3:
    print(f"Score: {score:.2f}")
    print(chunks[index])
    print("---")

print(f"Total chunks: {len(chunks)}")
print(f"\nChunk 1:\n{chunks[0]}")
print(f"\nChunk 2:\n{chunks[1]}")
print(embeddings.shape)