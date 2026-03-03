import chromadb
import ollama
from typing import List, Dict

# ====== CONFIG ======
PERSIST_DIR = r"C:\llama_pdf_rag\chroma_db"
COLLECTION_NAME = "pdf_chunks"

# Two-model setup
FAST_MODEL = "llama3.2:3b"     # for memory summarization + query rewrite
ANSWER_MODEL = "llama3.1:8b"   # for final answers

EMBED_MODEL = "nomic-embed-text"

TOP_K = 6  # reduce for speed; bump to 8-10 if missing answers
MAX_HISTORY_TURNS = 6  # last N user+assistant turns kept verbatim
# ====================


def embed_query(q: str):
    r = ollama.embeddings(model=EMBED_MODEL, prompt=q)
    return r["embedding"]


def rewrite_query(user_q: str, memory_summary: str) -> str:
    """
    Makes follow-ups work ("what about that limit?") by rewriting into a standalone query.
    Uses FAST_MODEL for speed.
    """
    prompt = f"""Rewrite the user's question into a standalone search query for retrieving passages from a PDF.
Use the memory summary only to resolve pronouns and references.
Keep it short and keyword-rich.

MEMORY SUMMARY:
{memory_summary}

USER QUESTION:
{user_q}

Standalone retrieval query:"""
    out = ollama.chat(
        model=FAST_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    return out["message"]["content"].strip().strip('"')


def update_memory_summary(memory_summary: str, history: List[Dict[str, str]]) -> str:
    """
    Maintains a compact long-term memory to avoid stuffing full history into the prompt.
    """
    # Only summarize the most recent exchange(s) to keep it cheap
    recent = history[-2:] if len(history) >= 2 else history

    recent_text = "\n".join([f"{m['role'].upper()}: {m['content']}" for m in recent])

    prompt = f"""You maintain a running memory summary of a conversation.
Update the memory summary using the latest messages. Keep it concise but useful for future follow-up questions.
Prefer: key entities, constraints, decisions, terminology.

CURRENT MEMORY SUMMARY:
{memory_summary}

LATEST MESSAGES:
{recent_text}

Updated memory summary:"""
    out = ollama.chat(
        model=FAST_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    return out["message"]["content"].strip()


def build_context(col, retrieval_query: str) -> str:
    qvec = embed_query(retrieval_query)
    res = col.query(
        query_embeddings=[qvec],
        n_results=TOP_K,
        include=["documents", "metadatas"],
    )
    docs = res["documents"][0]
    metas = res["metadatas"][0]

    blocks = []
    for d, m in zip(docs, metas):
        blocks.append(f"[page {m['page']}] {d}")
    return "\n\n".join(blocks)


def trim_history(history: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """
    Keep only the last MAX_HISTORY_TURNS turns (user+assistant pairs).
    """
    # Each turn roughly corresponds to 2 messages
    max_msgs = MAX_HISTORY_TURNS * 2
    if len(history) <= max_msgs:
        return history
    return history[-max_msgs:]


def answer(user_q: str, context: str, memory_summary: str, history: List[Dict[str, str]]) -> str:
    system = f"""You are a technical assistant.
Use the PDF context for facts, numbers, limits, and anything that must be grounded.
You may provide general engineering advice beyond the PDF, but you must clearly label it as "General advice (not from PDF)".

If the user asks for something that should be in the document (spec limits, procedures) and it's not in the provided context,
say you cannot find it in the retrieved passages and suggest what to search for.

CONVERSATION MEMORY (summary):
{memory_summary}
"""

    # Keep small recent history for conversational flow
    recent_history = trim_history(history)

    user_prompt = f"""PDF CONTEXT:
{context}

USER QUESTION:
{user_q}

RESPONSE FORMAT:
1) Answer (grounded in PDF when applicable)
2) Page citations used (from [page X] labels) when PDF-based
3) General advice (not from PDF), only if helpful and explicitly marked
"""

    messages = [{"role": "system", "content": system}]
    messages.extend(recent_history)
    messages.append({"role": "user", "content": user_prompt})

    out = ollama.chat(model=ANSWER_MODEL, messages=messages)
    return out["message"]["content"]


def main():
    client = chromadb.PersistentClient(path=PERSIST_DIR)
    col = client.get_collection(COLLECTION_NAME)

    history: List[Dict[str, str]] = []
    memory_summary = ""

    print("Conversational PDF Q&A ready.")
    print("Commands: /exit, /reset, /mode pdf, /mode brainstorm")
    mode = "pdf"  # pdf = RAG+grounding; brainstorm = no PDF context

    while True:
        user_q = input("\n> ").strip()
        if not user_q:
            continue

        if user_q.lower() in {"/exit", "exit", "quit"}:
            break

        if user_q.lower() == "/reset":
            history = []
            memory_summary = ""
            mode = "pdf"
            print("Reset conversation + memory.")
            continue

        if user_q.lower().startswith("/mode"):
            parts = user_q.split()
            if len(parts) == 2 and parts[1] in {"pdf", "brainstorm"}:
                mode = parts[1]
                print(f"Mode set to: {mode}")
            else:
                print("Usage: /mode pdf  OR  /mode brainstorm")
            continue

        # Rewrite follow-ups into standalone retrieval queries (helps a lot)
        retrieval_query = rewrite_query(user_q, memory_summary) if mode == "pdf" else user_q

        context = ""
        if mode == "pdf":
            context = build_context(col, retrieval_query)
        else:
            context = "No PDF context requested. Provide general reasoning and clearly label assumptions."

        # Generate answer
        history.append({"role": "user", "content": user_q})
        resp = answer(user_q, context, memory_summary, history)
        history.append({"role": "assistant", "content": resp})

        print("\n" + resp)

        # Update memory summary cheaply using FAST_MODEL
        memory_summary = update_memory_summary(memory_summary, history)

if __name__ == "__main__":
    main()