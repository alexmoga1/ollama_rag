import chromadb
import ollama

# ====== CONFIG ======
PERSIST_DIR = r"C:\llama_pdf_rag\chroma_db"
COLLECTION_NAME = "pdf_chunks"

CHAT_MODEL = "llama3.1:8b"
EMBED_MODEL = "nomic-embed-text"

TOP_K = 8
# ====================


def embed_query(q: str):
    r = ollama.embeddings(model=EMBED_MODEL, prompt=q)
    return r["embedding"]


def main():
    client = chromadb.PersistentClient(path=PERSIST_DIR)
    col = client.get_collection(COLLECTION_NAME)

    print("PDF Q&A ready.")
    print("Type a question, or 'exit' to quit.")

    while True:
        q = input("\n> ").strip()
        if not q:
            continue
        if q.lower() in {"exit", "quit"}:
            break

        qvec = embed_query(q)
        res = col.query(
            query_embeddings=[qvec],
            n_results=TOP_K,
            include=["documents", "metadatas"],
        )

        docs = res["documents"][0]
        metas = res["metadatas"][0]

        context_blocks = []
        used_pages = []
        for d, m in zip(docs, metas):
            context_blocks.append(f"[page {m['page']}] {d}")
            used_pages.append(m["page"])

        context = "\n\n".join(context_blocks)

        prompt = f"""You are answering questions using ONLY the provided PDF context.
If the answer is not in the context, say: "I don't know based on the provided document."

PDF CONTEXT:
{context}

QUESTION:
{q}

RESPONSE REQUIREMENTS:
1) Give a direct answer.
2) Cite the page numbers you used (from the context labels).
"""

        chat = ollama.chat(
            model=CHAT_MODEL,
            messages=[{"role": "user", "content": prompt}],
        )

        print("\n" + chat["message"]["content"])


if __name__ == "__main__":
    main()
