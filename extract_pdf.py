from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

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


print(f"Total chunks: {len(chunks)}")
print(f"\nChunk 1:\n{chunks[0]}")
print(f"\nChunk 2:\n{chunks[1]}")
print(embeddings.shape)