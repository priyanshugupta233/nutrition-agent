import os
import json
import math
from pathlib import Path
from dotenv import load_dotenv
from pypdf import PdfReader
from google import genai
from google.genai import types

load_dotenv()

EMBED_MODEL = "gemini-embedding-001"   # change if the docs list a newer text model
INDEX_FILE = "recipe_index.json"
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


def load_pdfs(folder="recipes"):
    """Read all PDFs in a folder and return a list of (filename, text)."""
    docs = []
    for pdf_path in Path(folder).glob("*.pdf"):
        reader = PdfReader(pdf_path)
        text = ""
        for page in reader.pages:
            text += (page.extract_text() or "") + "\n"
        docs.append((pdf_path.name, text))
    return docs


def split_into_chunks(text, size=500, overlap=50):
    """Cut long text into small overlapping pieces."""
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


def embed(texts, task_type):
    """Turn texts into vectors using Gemini (in the cloud)."""
    vectors = []
    for i in range(0, len(texts), 50):
        batch = texts[i:i + 50]
        result = client.models.embed_content(
            model=EMBED_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(task_type=task_type),
        )
        vectors.extend(e.values for e in result.embeddings)
    return vectors


def cosine(a, b):
    """How similar two vectors are (closer to 1 = more similar)."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b)


def build_index(folder="recipes"):
    """Read PDFs, chunk them, embed them and save everything to a JSON file."""
    sources, texts = [], []
    for name, text in load_pdfs(folder):
        for chunk in split_into_chunks(text):
            sources.append(name)
            texts.append(chunk)
    if not texts:
        print("No PDF text found in", folder)
        return
    vectors = embed(texts, "RETRIEVAL_DOCUMENT")
    records = [
        {"source": s, "text": t, "vector": v}
        for s, t, v in zip(sources, texts, vectors)
    ]
    Path(INDEX_FILE).write_text(json.dumps(records), encoding="utf-8")
    print("Stored chunks:", len(records))


def search_docs(query, n_results=3):
    """Search the recipe PDFs for the pieces most related to the query."""
    records = json.loads(Path(INDEX_FILE).read_text(encoding="utf-8"))
    query_vector = embed([query], "RETRIEVAL_QUERY")[0]
    ranked = sorted(records, key=lambda r: cosine(query_vector, r["vector"]), reverse=True)
    return [{"source": r["source"], "text": r["text"]} for r in ranked[:n_results]]


if __name__ == "__main__":
    build_index()
    for q in ["paneer and peas curry", "creamy rich gravy"]:
        print("\n🔎 Query:", q)
        for hit in search_docs(q):
            print(" -", hit["source"], "|", hit["text"][:150].replace("\n", " "))