import os
import re
import fitz  # PyMuPDF
import chromadb
import ollama

# ====== CONFIG ======
PDF_PATH = r"C:\llama_pdf_rag\data\manual.pdf"
PERSIST_DIR = r"C:\llama_pdf_rag\chroma_db"
COLLECTION_NAME = "pdf_chunks"

EMBED_MODEL = "nomic-embed-text"

CHUNK_SIZE = 1200     # characters
CHUNK_OVERLAP = 200   # characters
# ====================


def clean_text(s: str) -> str:
    # normalize whitespace but keep it readable
    s = s.replace("\x00", " ")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def chunk_text(text: str, chunk_size: int, overlap: int):
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks = []
    i = 0
    n = len(text)
    while i < n:
        chunk = text[i : i + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        i += (chunk_size - overlap)
    return chunks


def extract_pdf_text(pdf_path: str):
    doc = fitz.open(pdf_path)
    pages = []
    for pno in range(len(doc)):
        page = doc[pno]
        # best-effort extraction of selectable text
        text = page.get_text("text")
        pages.append((pno + 1, clean_text(text)))
    return pages


def embed_batch(texts):
    # Embeddings via Ollama; keep it simple and reliable
    vectors = []
    for t in texts:
        r = ollama.embeddings(model=EMBED_MODEL, prompt=t)
        vectors.append(r["embedding"])
    return vectors


def main():
    if not os.path.exists(PDF_PATH):
        raise FileNotFoundError(f"PDF not found: {PDF_PATH}")

    # Create/open persistent Chroma DB
    client = chromadb.PersistentClient(path=PERSIST_DIR)
    col = client.get_or_create_collection(name=COLLECTION_NAME)

    print(f"Reading PDF: {PDF_PATH}")
    pages = extract_pdf_text(PDF_PATH)

    ids, docs, metas = [], [], []

    for page_num, page_text in pages:
        if not page_text:
            continue

        chunks = chunk_text(page_text, CHUNK_SIZE, CHUNK_OVERLAP)
        for ci, c in enumerate(chunks):
            doc_id = f"p{page_num}_c{ci}"
            ids.append(doc_id)
            docs.append(c)
            metas.append({"page": page_num, "chunk": ci})

    if not docs:
        raise RuntimeError(
            "No text extracted. If the PDF is mostly scans/images, you'd need OCR."
        )

    print(f"Chunked into {len(docs)} chunks. Embedding with: {EMBED_MODEL}")

    vectors = embed_batch(docs)

    # Upsert into Chroma
    col.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=vectors)

    print(f"Done. Indexed {len(docs)} chunks into {PERSIST_DIR} (collection: {COLLECTION_NAME})")


if __name__ == "__main__":
    main()
