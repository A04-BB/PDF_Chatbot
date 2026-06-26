from pypdf import PdfReader

from pypdf import PdfReader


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


print(f"Total chunks: {len(chunks)}")
print(f"\nChunk 1:\n{chunks[0]}")
print(f"\nChunk 2:\n{chunks[1]}")