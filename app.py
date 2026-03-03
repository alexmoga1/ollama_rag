# app.py
# Fab Tool Assistant (Streamlit) — PDFs + Tribal Notes + Dedup + Deprecation/Supersede
#
# What’s new vs prior version:
# - Notes are “future-proofed” with lifecycle fields:
#     status: active | deprecated | superseded | obsolete_tool
#     deprecated_at, deprecated_reason, superseded_by_note_id
# - Append-only event log storage (no in-place edits needed):
#     C:\llama_pdf_rag\kb\notes\notes_events.jsonl
#   The app rebuilds “current notes state” by replaying events.
# - Retrieval defaults to ACTIVE notes only (toggle to include inactive)
# - Duplicate prevention:
#     1) Fingerprint hash (exact/near-exact duplicates)
#     2) Similarity check (embedding search) before saving
# - Manage Notes tab:
#     - Search/filter notes
#     - Deprecate / Reactivate
#     - Supersede (point duplicates to a canonical note)
#     - Re-index affected notes so retrieval respects new status
#
# Prereqs (in venv):
#   pip install streamlit chromadb ollama numpy pymupdf
#
# Run:
#   cd C:\llama_pdf_rag
#   venv\Scripts\activate
#   streamlit run app.py

import os
import json
import time
import re
import uuid
import hashlib
import subprocess
from typing import List, Dict, Tuple, Optional

import streamlit as st
import chromadb
import ollama
import fitz  # PyMuPDF


# =======================
# CONFIG: Paths & Storage
# =======================
BASE_DIR = r"C:\llama_pdf_rag"
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_db")

KB_DIR = os.path.join(BASE_DIR, "kb")
NOTES_DIR = os.path.join(KB_DIR, "notes")
ATTACH_DIR = os.path.join(NOTES_DIR, "attachments")

# Event log (append-only)
NOTES_EVENTS_FILE = os.path.join(NOTES_DIR, "notes_events.jsonl")

# Chroma collections
SPEC_COLLECTION = "pdf_chunks"     # created by build_index.py
NOTES_COLLECTION = "case_notes"    # created by this app

# Defaults (override via sidebar)
DEFAULT_TOP_K_NOTES = 5
DEFAULT_TOP_K_SPEC = 5
DEFAULT_MAX_HISTORY_TURNS = 6

DEFAULT_FAST_MODEL = "llama3.1:8b"        # rewrite + memory
DEFAULT_ANSWER_MODEL = "llama3.1:8b"      # final response
DEFAULT_EMBED_MODEL = "nomic-embed-text"

# Chunking for NOTES (not PDFs)
NOTE_CHUNK_SIZE = 900
NOTE_CHUNK_OVERLAP = 150

# Duplicate detection thresholds (tune later)
# Smaller distance = more similar (Chroma distance depends on metric; treat as heuristic)
SIMILARITY_DISTANCE_STRONG = 0.25
SIMILARITY_DISTANCE_WEAK = 0.35

# Limit how much note text to show in duplicate previews
PREVIEW_CHARS = 600


# =======================
# Taxonomy (cascading dropdowns)
# =======================
TAXONOMY = {
    "AMHS": {
        "ODS": {},
        "EXP": {},
        "HC": {},
        "Track": {},
    },
    "BCD": {
        "CMP": {
            "NH4_CDU": {},
            "HF_CDU": {},
            "STI_CDU": {},
            "W_CDU": {},
            "OXD_CDU": {},
        }
    }
}


# =======================
# Utilities
# =======================
def ensure_dirs():
    os.makedirs(BASE_DIR, exist_ok=True)
    os.makedirs(CHROMA_DIR, exist_ok=True)
    os.makedirs(KB_DIR, exist_ok=True)
    os.makedirs(NOTES_DIR, exist_ok=True)
    os.makedirs(ATTACH_DIR, exist_ok=True)
    if not os.path.exists(NOTES_EVENTS_FILE):
        # Create empty file so it exists
        with open(NOTES_EVENTS_FILE, "a", encoding="utf-8"):
            pass


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime())


def clean_text(s: str) -> str:
    s = s.replace("\x00", " ")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def normalize_for_fingerprint(s: str) -> str:
    # Normalize to catch near-exact duplicates:
    # - lower
    # - collapse whitespace
    # - remove obvious timestamps/ids-like patterns (heuristic)
    s = s.lower()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"\b\d{4}-\d{2}-\d{2}[t ]\d{2}:\d{2}:\d{2}\b", "", s)
    s = re.sub(r"\b[a-f0-9]{10,}\b", "", s)  # remove long hex ids
    return s.strip()


def fingerprint_text(s: str) -> str:
    n = normalize_for_fingerprint(s)
    return hashlib.sha256(n.encode("utf-8", errors="ignore")).hexdigest()


def chunk_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    text = text.strip()
    if not text:
        return []
    chunks = []
    i = 0
    n = len(text)
    step = chunk_size - overlap
    while i < n:
        c = text[i:i + chunk_size].strip()
        if c:
            chunks.append(c)
        i += step
    return chunks


def get_ollama_models() -> List[str]:
    try:
        out = subprocess.check_output(["ollama", "list"], text=True, stderr=subprocess.STDOUT)
    except Exception:
        return []
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    if len(lines) <= 1:
        return []
    models = []
    for ln in lines[1:]:
        parts = ln.split()
        if parts:
            models.append(parts[0])
    return models


def embed_one(text: str, embed_model: str) -> List[float]:
    r = ollama.embeddings(model=embed_model, prompt=text)
    return r["embedding"]


def rewrite_query(user_q: str, memory_summary: str, fast_model: str) -> str:
    prompt = f"""Rewrite the user's question into a standalone search query for retrieving passages from internal docs/notes.
Use the memory summary only to resolve pronouns and references.
Keep it short and keyword-rich. Include tool/module keywords and error codes if present.

MEMORY SUMMARY:
{memory_summary}

USER QUESTION:
{user_q}

Standalone retrieval query:"""
    out = ollama.chat(model=fast_model, messages=[{"role": "user", "content": prompt}])
    return out["message"]["content"].strip().strip('"')


def update_memory_summary(memory_summary: str, latest_messages: List[Dict[str, str]], fast_model: str) -> str:
    recent_text = "\n".join([f"{m['role'].upper()}: {m['content']}" for m in latest_messages])
    prompt = f"""You maintain a running memory summary of a conversation.
Update the memory summary using the latest messages. Keep it concise but useful for follow-ups.
Prefer: key entities, toolsets/modules, constraints, decisions, what was tried.

CURRENT MEMORY SUMMARY:
{memory_summary}

LATEST MESSAGES:
{recent_text}

Updated memory summary:"""
    out = ollama.chat(model=fast_model, messages=[{"role": "user", "content": prompt}])
    return out["message"]["content"].strip()


def trim_history(history: List[Dict[str, str]], max_turns: int) -> List[Dict[str, str]]:
    max_msgs = max_turns * 2
    return history if len(history) <= max_msgs else history[-max_msgs:]


def approx_stats(context: str, history: List[Dict[str, str]], memory_summary: str) -> Dict[str, int]:
    return {
        "context_chars": len(context),
        "memory_summary_chars": len(memory_summary),
        "history_chars": sum(len(m["content"]) for m in history),
    }


def extract_text_from_pdf_bytes(pdf_bytes: bytes) -> str:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    parts = []
    for pno in range(len(doc)):
        parts.append(doc[pno].get_text("text"))
    return clean_text("\n\n".join(parts))


def read_text_file_bytes(b: bytes) -> str:
    try:
        return clean_text(b.decode("utf-8", errors="ignore"))
    except Exception:
        return clean_text(b.decode("latin-1", errors="ignore"))


# =======================
# Event log storage (append-only)
# =======================
def append_event(evt: Dict):
    ensure_dirs()
    with open(NOTES_EVENTS_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(evt, ensure_ascii=False) + "\n")


def load_notes_state() -> Dict[str, Dict]:
    """
    Replays events to build the current note state:
      note_id -> note_object (latest)
    """
    ensure_dirs()
    state: Dict[str, Dict] = {}
    if not os.path.exists(NOTES_EVENTS_FILE):
        return state

    with open(NOTES_EVENTS_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                evt = json.loads(line)
            except Exception:
                continue

            etype = evt.get("type")
            note_id = evt.get("note_id")
            if not note_id:
                continue

            if etype == "note_created":
                note = evt.get("note")
                if isinstance(note, dict):
                    state[note_id] = note

            elif etype == "note_updated":
                patch = evt.get("patch", {})
                if note_id in state and isinstance(patch, dict):
                    state[note_id].update(patch)

            elif etype == "note_deprecated":
                if note_id in state:
                    state[note_id].update({
                        "status": "deprecated",
                        "deprecated_at": evt.get("deprecated_at", now_iso()),
                        "deprecated_reason": evt.get("deprecated_reason", ""),
                    })

            elif etype == "note_reactivated":
                if note_id in state:
                    state[note_id].update({
                        "status": "active",
                        "deprecated_at": "",
                        "deprecated_reason": "",
                        "superseded_by_note_id": "",
                    })

            elif etype == "note_superseded":
                if note_id in state:
                    state[note_id].update({
                        "status": "superseded",
                        "superseded_by_note_id": evt.get("superseded_by_note_id", ""),
                        "deprecated_at": evt.get("superseded_at", now_iso()),
                        "deprecated_reason": evt.get("reason", "Superseded"),
                    })

    return state


# =======================
# Chroma helpers
# =======================
@st.cache_resource
def get_chroma_client():
    return chromadb.PersistentClient(path=CHROMA_DIR)


def get_or_create_collection(name: str):
    client = get_chroma_client()
    try:
        return client.get_collection(name)
    except Exception:
        return client.get_or_create_collection(name=name)


def safe_get_collection(name: str):
    client = get_chroma_client()
    try:
        return client.get_collection(name)
    except Exception:
        return None


def normalize_distance(d: Optional[float]) -> float:
    if d is None:
        return 1e9
    return float(d)


# =======================
# Notes: attachments + indexing
# =======================
def save_attachments(note_id: str, uploads) -> List[Dict]:
    if not uploads:
        return []

    note_dir = os.path.join(ATTACH_DIR, note_id)
    os.makedirs(note_dir, exist_ok=True)

    metas = []
    for up in uploads:
        data = up.getvalue()
        fname = up.name
        path = os.path.join(note_dir, fname)
        with open(path, "wb") as f:
            f.write(data)
        metas.append({
            "filename": fname,
            "path": path,
            "size_bytes": len(data),
            "mime": up.type
        })
    return metas


def build_note_retrieval_text(note: Dict) -> str:
    tool_path = f"{note.get('toolset','?')}>{note.get('area','?')}>{note.get('module','?')}"
    fields = [
        f"ToolPath: {tool_path}",
        f"Status: {note.get('status','active')}",
        f"Title: {note.get('title','')}",
        f"Symptom: {note.get('symptom','')}",
        f"Alarms: {note.get('alarms','')}",
        f"Cause: {note.get('cause','')}",
        f"Fix: {note.get('fix','')}",
        f"Verification: {note.get('verification','')}",
        f"Context: {note.get('context','')}",
        f"RawNarrative: {note.get('narrative','')}",
    ]
    attach_text = note.get("attachment_text", "")
    if attach_text:
        fields.append(f"AttachmentText: {attach_text}")

    # Include supersede pointer in retrieval text (helps explain why a note is inactive)
    if note.get("status") == "superseded" and note.get("superseded_by_note_id"):
        fields.append(f"SupersededBy: {note.get('superseded_by_note_id')}")

    return clean_text("\n".join([f for f in fields if f and f.strip()]))


def note_chunk_ids(note_id: str, max_chunks: int = 2000) -> List[str]:
    # Deterministic IDs. We don’t know chunk count without building it, so we delete by prefix using list scan.
    # For simplicity: when reindexing, we fetch ids via where filter note_id.
    return []


def delete_note_chunks(note_id: str):
    col = safe_get_collection(NOTES_COLLECTION)
    if not col:
        return
    # Chroma doesn't support delete by prefix directly, but does support where clause deletes.
    # We'll delete by metadata note_id.
    try:
        col.delete(where={"note_id": note_id})
    except Exception:
        # If delete(where=) not supported by your Chroma version, fallback to id list scan:
        try:
            data = col.get(where={"note_id": note_id}, include=["ids"])
            ids = data.get("ids", [])
            if ids:
                col.delete(ids=ids)
        except Exception:
            pass


def upsert_note_chunks(note: Dict, embed_model: str):
    col = get_or_create_collection(NOTES_COLLECTION)

    retrieval_text = build_note_retrieval_text(note)
    chunks = chunk_text(retrieval_text, NOTE_CHUNK_SIZE, NOTE_CHUNK_OVERLAP)
    if not chunks:
        return

    ids = []
    docs = []
    metas = []
    embs = []

    note_id = note["note_id"]
    for i, c in enumerate(chunks):
        chunk_id = f"note_{note_id}_c{i}"
        ids.append(chunk_id)
        docs.append(c)
        metas.append({
            "source_type": "note",
            "note_id": note_id,
            "chunk": i,
            "toolset": note.get("toolset"),
            "area": note.get("area"),
            "module": note.get("module"),
            "created_at": note.get("created_at"),
            "author": note.get("author"),
            "confidence": note.get("confidence"),
            "status": note.get("status", "active"),
            "fingerprint": note.get("fingerprint", ""),
            "superseded_by_note_id": note.get("superseded_by_note_id", ""),
        })
        embs.append(embed_one(c, embed_model=embed_model))

    col.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=embs)


def reindex_note(note: Dict, embed_model: str):
    # Remove old chunks and re-upsert with updated metadata/status
    delete_note_chunks(note["note_id"])
    upsert_note_chunks(note, embed_model=embed_model)


# =======================
# Duplicate detection
# =======================
def find_exact_duplicates_by_fingerprint(notes_state: Dict[str, Dict], fp: str, toolset: str, area: str, module: str) -> List[Dict]:
    matches = []
    for nid, n in notes_state.items():
        if n.get("fingerprint") != fp:
            continue
        # Scope duplicates by taxonomy path (can relax later if you want)
        if n.get("toolset") == toolset and n.get("area") == area and n.get("module") == module:
            matches.append(n)
    return matches


def find_similar_notes_by_embedding(
    embed_model: str,
    query_text: str,
    toolset: str,
    area: str,
    module: str,
    include_inactive: bool,
    k: int = 6
) -> List[Dict]:
    col = safe_get_collection(NOTES_COLLECTION)
    if not col:
        return []

    qvec = embed_one(query_text, embed_model=embed_model)

    where = {"toolset": toolset, "area": area, "module": module}
    if not include_inactive:
        where["status"] = "active"

    # If your Chroma version errors on multi-key where, relax to fewer keys.
    try:
        res = col.query(
            query_embeddings=[qvec],
            n_results=k,
            include=["documents", "metadatas", "distances"],
            where=where
        )
    except Exception:
        # fallback: no where filter, then post-filter
        res = col.query(
            query_embeddings=[qvec],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )

    docs = res["documents"][0]
    metas = res["metadatas"][0]
    dists = res.get("distances", [[None]*len(docs)])[0]
    ids = res.get("ids", [[None]*len(docs)])[0]

    out = []
    for doc, meta, dist, _id in zip(docs, metas, dists, ids):
        # post-filter taxonomy/status if needed
        if meta.get("toolset") != toolset or meta.get("area") != area or meta.get("module") != module:
            continue
        if (not include_inactive) and meta.get("status") != "active":
            continue
        out.append({
            "chunk_id": _id,
            "note_id": meta.get("note_id"),
            "status": meta.get("status"),
            "distance": normalize_distance(dist),
            "text": doc
        })

    # Deduplicate by note_id (we queried chunks)
    best_by_note = {}
    for item in out:
        nid = item["note_id"]
        if not nid:
            continue
        if nid not in best_by_note or item["distance"] < best_by_note[nid]["distance"]:
            best_by_note[nid] = item

    results = list(best_by_note.values())
    results.sort(key=lambda x: x["distance"])
    return results[:k]


# =======================
# Retrieval: merge notes + specs
# =======================
def build_merged_context(
    retrieval_query: str,
    embed_model: str,
    top_k_notes: int,
    top_k_spec: int,
    toolset: Optional[str] = None,
    area: Optional[str] = None,
    module: Optional[str] = None,
    include_inactive_notes: bool = False,
) -> Tuple[str, List[Dict[str, str]]]:
    qvec = embed_one(retrieval_query, embed_model=embed_model)

    debug_items: List[Dict[str, str]] = []
    blocks: List[str] = []

    # Notes
    notes_col = safe_get_collection(NOTES_COLLECTION)
    if notes_col and top_k_notes > 0:
        where = {}
        if toolset: where["toolset"] = toolset
        if area: where["area"] = area
        if module: where["module"] = module
        if not include_inactive_notes:
            where["status"] = "active"

        try:
            res = notes_col.query(
                query_embeddings=[qvec],
                n_results=top_k_notes,
                include=["documents", "metadatas", "distances"],
                where=where if where else None
            )
        except Exception:
            res = notes_col.query(
                query_embeddings=[qvec],
                n_results=top_k_notes,
                include=["documents", "metadatas", "distances"],
            )

        docs = res["documents"][0]
        metas = res["metadatas"][0]
        dists = res.get("distances", [[None]*len(docs)])[0]
        ids = res.get("ids", [[None]*len(docs)])[0]
        

        for doc, meta, dist, _id in zip(docs, metas, dists, ids):
            # Post-filter if where failed above
            if toolset and meta.get("toolset") != toolset:
                continue
            if area and meta.get("area") != area:
                continue
            if module and meta.get("module") != module:
                continue
            if (not include_inactive_notes) and meta.get("status") != "active":
                continue

            debug_items.append({
                "source": "note",
                "id": _id,
                "distance": normalize_distance(dist),
                "meta": meta,
                "text": doc
            })

    # Specs
    spec_col = safe_get_collection(SPEC_COLLECTION)
    if spec_col and top_k_spec > 0:
        res = spec_col.query(
            query_embeddings=[qvec],
            n_results=top_k_spec,
            include=["documents", "metadatas", "distances"],
        )
        docs = res["documents"][0]
        metas = res["metadatas"][0]
        dists = res.get("distances", [[None]*len(docs)])[0]
        ids = res.get("ids", [[None]*len(docs)])[0]

        for doc, meta, dist, _id in zip(docs, metas, dists, ids):
            debug_items.append({
                "source": "spec",
                "id": _id,
                "distance": normalize_distance(dist),
                "meta": meta,
                "text": doc
            })

    debug_items.sort(key=lambda x: x["distance"])

    for item in debug_items:
        if item["source"] == "spec":
            page = item["meta"].get("page", "?")
            blocks.append(f"[SPEC page {page}] {item['text']}")
        else:
            m = item["meta"]
            tag = f"{m.get('toolset','?')}>{m.get('area','?')}>{m.get('module','?')}"
            note_id = m.get("note_id", "?")
            status = m.get("status", "active")
            blocks.append(f"[NOTE {tag} status:{status} id:{note_id}] {item['text']}")

    return "\n\n".join(blocks), debug_items


# =======================
# Answering
# =======================
def generate_answer(
    user_q: str,
    context: str,
    memory_summary: str,
    history: List[Dict[str, str]],
    max_turns: int,
    mode: str,
    answer_model: str,
) -> str:
    system = f"""You are a technical assistant for fab tools.

If mode is "PDF Grounded":
- Use the provided context for facts, numbers, limits, procedures, and anything that must be grounded.
- Context may include:
  [SPEC page X] chunks from manuals/spec PDFs
  [NOTE ...] chunks from tribal notes (may include status tags)
- Prefer NOTE content for fixes/troubleshooting if it is directly applicable, but do not contradict hard limits from SPEC.
- If the answer is not in the provided context, say you cannot find it in retrieved passages and suggest what to search for.

If mode is "Brainstorm":
- Provide general reasoning and clearly label assumptions.
- Do not claim something is in the SPEC/NOTE context unless explicitly provided.

CONVERSATION MEMORY (summary):
{memory_summary}
"""
    recent_history = trim_history(history, max_turns)

    if mode == "PDF Grounded":
        user_prompt = f"""CONTEXT:
{context}

USER QUESTION:
{user_q}

RESPONSE REQUIREMENTS:
1) Answer (grounded in context when applicable)
2) Cite sources you used:
   - For SPEC: cite page numbers from labels like [SPEC page 12]
   - For NOTES: cite note ids from labels like [NOTE ... id:abcd]
3) If you add anything beyond context, label it: "General advice (not from context)"
"""
    else:
        user_prompt = f"""USER QUESTION:
{user_q}

RESPONSE REQUIREMENTS:
1) Provide a practical answer
2) Clearly label assumptions
3) Do not claim you checked internal docs in this mode
"""

    messages = [{"role": "system", "content": system}]
    messages.extend(recent_history)
    messages.append({"role": "user", "content": user_prompt})

    out = ollama.chat(model=answer_model, messages=messages)
    return out["message"]["content"]


# =======================
# Streamlit state
# =======================
def ensure_state():
    if "history" not in st.session_state:
        st.session_state.history = []
    if "memory_summary" not in st.session_state:
        st.session_state.memory_summary = ""
    if "mode" not in st.session_state:
        st.session_state.mode = "PDF Grounded"

    if "fast_model" not in st.session_state:
        st.session_state.fast_model = DEFAULT_FAST_MODEL
    if "answer_model" not in st.session_state:
        st.session_state.answer_model = DEFAULT_ANSWER_MODEL
    if "embed_model" not in st.session_state:
        st.session_state.embed_model = DEFAULT_EMBED_MODEL

    if "ollama_models" not in st.session_state:
        st.session_state.ollama_models = []

    if "debug_show_rewrite" not in st.session_state:
        st.session_state.debug_show_rewrite = True
    if "debug_show_chunks" not in st.session_state:
        st.session_state.debug_show_chunks = False
    if "debug_show_stats" not in st.session_state:
        st.session_state.debug_show_stats = True

    if "filter_toolset" not in st.session_state:
        st.session_state.filter_toolset = "(none)"
    if "filter_area" not in st.session_state:
        st.session_state.filter_area = "(none)"
    if "filter_module" not in st.session_state:
        st.session_state.filter_module = "(none)"

    if "include_inactive_notes" not in st.session_state:
        st.session_state.include_inactive_notes = False

    if "notes_state" not in st.session_state:
        st.session_state.notes_state = load_notes_state()

    if "notes_state_last_load" not in st.session_state:
        st.session_state.notes_state_last_load = time.time()

    if "dupe_override_ok" not in st.session_state:
        st.session_state.dupe_override_ok = False


def reload_notes_state():
    st.session_state.notes_state = load_notes_state()
    st.session_state.notes_state_last_load = time.time()


def taxonomy_select(prefix: str) -> Tuple[str, str, str]:
    toolsets = list(TAXONOMY.keys())
    toolset = st.selectbox(f"{prefix} Toolset", options=toolsets, index=0)

    areas_dict = TAXONOMY.get(toolset, {})
    areas = list(areas_dict.keys())
    area = st.selectbox(f"{prefix} Area", options=areas, index=0)

    modules_dict = areas_dict.get(area, {})
    modules = list(modules_dict.keys())
    if modules:
        module = st.selectbox(f"{prefix} Module", options=modules, index=0)
    else:
        module = ""
        st.caption("No module level for this selection.")
    return toolset, area, module


# =======================
# Notes creation flow
# =======================
def build_note_object(
    toolset: str,
    area: str,
    module: str,
    title: str,
    author: str,
    confidence: str,
    alarms: str,
    symptom: str,
    cause: str,
    fix: str,
    verification: str,
    context: str,
    narrative: str,
    attachment_metas: List[Dict],
    attachment_text: str,
) -> Dict:
    note_id = uuid.uuid4().hex[:12]
    created_at = now_iso()

    # Lifecycle fields
    status = "active"
    deprecated_at = ""
    deprecated_reason = ""
    superseded_by_note_id = ""

    note = {
        "note_id": note_id,
        "created_at": created_at,

        "toolset": toolset,
        "area": area,
        "module": module,

        "title": title,
        "author": author,
        "confidence": confidence,

        "alarms": alarms,
        "symptom": symptom,
        "cause": cause,
        "fix": fix,
        "verification": verification,
        "context": context,

        "narrative": narrative,

        "attachments": attachment_metas,
        "attachment_text": attachment_text,

        "status": status,
        "deprecated_at": deprecated_at,
        "deprecated_reason": deprecated_reason,
        "superseded_by_note_id": superseded_by_note_id,
    }

    # Fingerprint the canonical retrieval text
    retrieval_text = build_note_retrieval_text(note)
    note["fingerprint"] = fingerprint_text(retrieval_text)

    return note


def notes_tab():
    st.subheader("Add Tribal Knowledge Note")
    st.caption("Fast entry: taxonomy + narrative. Optional: structured fields and attachments. The app will index notes automatically.")

    toolset, area, module = taxonomy_select(prefix="Note")

    col1, col2 = st.columns([2, 1])
    with col1:
        title = st.text_input("Title (short)", value="")
        narrative = st.text_area("Narrative (voice-to-text friendly)", height=180, placeholder="What happened? What fixed it? What did you verify?")

    with col2:
        author = st.text_input("Author", value="")
        confidence = st.selectbox("Confidence", options=["low", "medium", "high"], index=1)
        alarms = st.text_input("Alarms / error codes (optional)", value="")
        symptom = st.text_input("Symptom (optional)", value="")
        cause = st.text_input("Cause (optional)", value="")
        fix = st.text_area("Fix steps (optional)", height=100)
        verification = st.text_area("Verification (optional)", height=80)
        context = st.text_input("Context (tool id / SW version / conditions)", value="")

    uploads = st.file_uploader(
        "Attachments (optional: txt/pdf/log/md). Text will be extracted and added to the note.",
        accept_multiple_files=True,
        type=["txt", "pdf", "log", "md"]
    )

    extracted_attachment_text = ""
    if uploads:
        texts = []
        for up in uploads:
            b = up.getvalue()
            name = up.name.lower()
            if name.endswith(".pdf"):
                try:
                    texts.append(extract_text_from_pdf_bytes(b))
                except Exception:
                    texts.append("")
            else:
                try:
                    texts.append(read_text_file_bytes(b))
                except Exception:
                    texts.append("")
        extracted_attachment_text = clean_text("\n\n".join([t for t in texts if t]))
        if extracted_attachment_text:
            with st.expander("Preview extracted attachment text"):
                st.text_area("Extracted text", value=extracted_attachment_text[:20000], height=200)

    st.divider()
    st.markdown("### Duplicate protection")

    include_inactive_for_dupe = st.checkbox("Include inactive notes when checking duplicates", value=False)
    run_dupe_check = st.button("Check for duplicates", type="secondary")

    # Save flow uses a two-step confirm if duplicates are found.
    # 1) Check duplicates
    # 2) Save note (+ requires checkbox if duplicates flagged)
    dupe_report = None
    if run_dupe_check:
        ensure_dirs()
        # Save attachments to disk only when saving. For duplicate check, we just build a temporary note (no files written).
        temp_note = build_note_object(
            toolset, area, module,
            title, author, confidence,
            alarms, symptom, cause, fix, verification, context,
            narrative,
            attachment_metas=[],  # not saving yet
            attachment_text=extracted_attachment_text
        )

        notes_state = st.session_state.notes_state

        exact_dupes = find_exact_duplicates_by_fingerprint(
            notes_state, temp_note["fingerprint"], toolset, area, module
        )

        retrieval_text = build_note_retrieval_text(temp_note)
        similar = find_similar_notes_by_embedding(
            embed_model=st.session_state.embed_model,
            query_text=retrieval_text,
            toolset=toolset,
            area=area,
            module=module,
            include_inactive=include_inactive_for_dupe,
            k=6
        )

        dupe_report = {
            "fingerprint": temp_note["fingerprint"],
            "exact_dupes": exact_dupes,
            "similar": similar
        }
        st.session_state.last_dupe_report = dupe_report
        st.session_state.dupe_override_ok = False

    if "last_dupe_report" in st.session_state and st.session_state.last_dupe_report:
        dupe_report = st.session_state.last_dupe_report

        exact_dupes = dupe_report.get("exact_dupes", [])
        similar = dupe_report.get("similar", [])

        if exact_dupes:
            st.warning(f"Exact duplicate detected by fingerprint: {len(exact_dupes)} match(es).")
            for n in exact_dupes[:5]:
                st.markdown(f"- Note **{n['note_id']}** (status: {n.get('status','?')}) — {n.get('title','')}")
                st.code(build_note_retrieval_text(n)[:PREVIEW_CHARS])

        strong = [x for x in similar if x["distance"] <= SIMILARITY_DISTANCE_STRONG]
        weak = [x for x in similar if SIMILARITY_DISTANCE_STRONG < x["distance"] <= SIMILARITY_DISTANCE_WEAK]

        if strong or weak:
            st.info("Similar notes found (embedding similarity). Lower distance = more similar.")
            if strong:
                st.markdown("**Strong matches:**")
                for x in strong:
                    st.markdown(f"- Note **{x['note_id']}** dist {x['distance']:.4f} (status: {x.get('status','?')})")
                    st.code(x["text"][:PREVIEW_CHARS])
            if weak:
                st.markdown("**Possible matches:**")
                for x in weak:
                    st.markdown(f"- Note **{x['note_id']}** dist {x['distance']:.4f} (status: {x.get('status','?')})")
                    st.code(x["text"][:PREVIEW_CHARS])

        if exact_dupes or strong:
            st.session_state.dupe_override_ok = st.checkbox(
                "I reviewed potential duplicates and still want to save this note",
                value=st.session_state.dupe_override_ok
            )

    st.divider()
    save_btn = st.button("Save Note + Index", type="primary")

    if save_btn:
        # If duplicates flagged strongly and user hasn't acknowledged, block save
        last = st.session_state.get("last_dupe_report", None)
        has_blocking_dupe = False
        if last:
            if last.get("exact_dupes"):
                has_blocking_dupe = True
            else:
                strong = [x for x in last.get("similar", []) if x["distance"] <= SIMILARITY_DISTANCE_STRONG]
                if strong:
                    has_blocking_dupe = True

        if has_blocking_dupe and not st.session_state.dupe_override_ok:
            st.error("Duplicate protection blocked save. Run 'Check for duplicates' and confirm the override checkbox to save anyway.")
            return

        ensure_dirs()

        # Save attachments to disk now
        # (attachments are stored under attachments/<note_id>/...)
        # Since note_id is created inside build_note_object, we create note first with empty attachments,
        # then save attachments using note_id, then patch note with attachment metadata.
        note = build_note_object(
            toolset, area, module,
            title, author, confidence,
            alarms, symptom, cause, fix, verification, context,
            narrative,
            attachment_metas=[],  # filled after saving files
            attachment_text=extracted_attachment_text
        )

        attachment_metas = save_attachments(note["note_id"], uploads)
        note["attachments"] = attachment_metas

        # Write event: created
        append_event({
            "type": "note_created",
            "note_id": note["note_id"],
            "created_at": now_iso(),
            "note": note
        })

        # Update local state + index
        st.session_state.notes_state[note["note_id"]] = note
        try:
            reindex_note(note, embed_model=st.session_state.embed_model)
            st.success(f"Saved + indexed note: {note['note_id']}")
            # Clear dupe state
            st.session_state.last_dupe_report = None
            st.session_state.dupe_override_ok = False
        except Exception as e:
            st.error("Saved note, but indexing failed. See error below.")
            st.exception(e)


# =======================
# Manage notes tab
# =======================
def manage_notes_tab():
    st.subheader("Manage Notes (Deprecate / Supersede / Reactivate)")
    st.caption("Notes are stored as an append-only event log. Actions here create new events and re-index affected notes.")

    notes_state = st.session_state.notes_state
    if not notes_state:
        st.info("No notes found yet.")
        return

    # Filters
    c1, c2, c3, c4 = st.columns([1, 1, 1, 2])
    with c1:
        toolset_filter = st.selectbox("Toolset", options=["(any)"] + list(TAXONOMY.keys()), index=0)
    with c2:
        area_filter = st.text_input("Area (optional)", value="")
    with c3:
        status_filter = st.selectbox("Status", options=["(any)", "active", "deprecated", "superseded", "obsolete_tool"], index=0)
    with c4:
        q = st.text_input("Search (title/symptom/alarms/narrative)", value="")

    # Build list
    items = list(notes_state.values())

    def matches(n: Dict) -> bool:
        if toolset_filter != "(any)" and n.get("toolset") != toolset_filter:
            return False
        if area_filter and n.get("area") != area_filter:
            return False
        if status_filter != "(any)" and n.get("status", "active") != status_filter:
            return False
        if q:
            hay = " ".join([
                n.get("title",""),
                n.get("symptom",""),
                n.get("alarms",""),
                n.get("fix",""),
                n.get("verification",""),
                n.get("narrative",""),
                n.get("context",""),
            ]).lower()
            if q.lower() not in hay:
                return False
        return True

    items = [n for n in items if matches(n)]
    items.sort(key=lambda n: (n.get("status","active") != "active", n.get("created_at","")), reverse=False)

    st.write(f"Matching notes: {len(items)}")

    # Pick note
    note_labels = [
        f"{n['note_id']} | {n.get('status','active')} | {n.get('toolset','?')}>{n.get('area','?')}>{n.get('module','?')} | {n.get('title','')}"
        for n in items
    ]

    if not note_labels:
        st.info("No notes match your filters.")
        return

    selected_idx = st.selectbox("Select a note", options=list(range(len(note_labels))), format_func=lambda i: note_labels[i])
    note = items[selected_idx]
    note_id = note["note_id"]

    st.markdown("### Note details")
    st.json(note)

    st.divider()
    st.markdown("### Actions")

    # Deprecate
    dep_reason = st.text_input("Deprecation reason", value="")
    dep_cols = st.columns([1, 1, 2])
    with dep_cols[0]:
        if st.button("Deprecate", type="secondary"):
            append_event({
                "type": "note_deprecated",
                "note_id": note_id,
                "deprecated_at": now_iso(),
                "deprecated_reason": dep_reason
            })
            # Update state + reindex
            note["status"] = "deprecated"
            note["deprecated_at"] = now_iso()
            note["deprecated_reason"] = dep_reason
            st.session_state.notes_state[note_id] = note
            try:
                reindex_note(note, embed_model=st.session_state.embed_model)
                st.success(f"Deprecated note {note_id} and re-indexed.")
            except Exception as e:
                st.error("Deprecated note, but re-index failed.")
                st.exception(e)

    # Reactivate
    with dep_cols[1]:
        if st.button("Reactivate", type="secondary"):
            append_event({
                "type": "note_reactivated",
                "note_id": note_id,
                "reactivated_at": now_iso(),
            })
            note["status"] = "active"
            note["deprecated_at"] = ""
            note["deprecated_reason"] = ""
            note["superseded_by_note_id"] = ""
            st.session_state.notes_state[note_id] = note
            try:
                reindex_note(note, embed_model=st.session_state.embed_model)
                st.success(f"Reactivated note {note_id} and re-indexed.")
            except Exception as e:
                st.error("Reactivated note, but re-index failed.")
                st.exception(e)

    st.divider()

    # Supersede (merge pointer)
    st.markdown("#### Supersede (mark this note as replaced by another)")
    # Suggest candidate canonical notes in same taxonomy
    same_path = [
        n for n in st.session_state.notes_state.values()
        if n.get("toolset") == note.get("toolset")
        and n.get("area") == note.get("area")
        and n.get("module") == note.get("module")
        and n.get("note_id") != note_id
    ]
    same_path.sort(key=lambda n: (n.get("status","active") != "active", n.get("created_at","")), reverse=False)
    canon_options = ["(choose)"] + [n["note_id"] for n in same_path]
    canon = st.selectbox("Superseded by note_id", options=canon_options, index=0)
    sup_reason = st.text_input("Reason (optional)", value="Duplicate / merged into canonical note")
    if st.button("Supersede this note", type="primary"):
        if canon == "(choose)":
            st.error("Pick a canonical note_id to supersede this note with.")
            return
        append_event({
            "type": "note_superseded",
            "note_id": note_id,
            "superseded_by_note_id": canon,
            "superseded_at": now_iso(),
            "reason": sup_reason
        })
        note["status"] = "superseded"
        note["superseded_by_note_id"] = canon
        note["deprecated_at"] = now_iso()
        note["deprecated_reason"] = sup_reason
        st.session_state.notes_state[note_id] = note
        try:
            reindex_note(note, embed_model=st.session_state.embed_model)
            st.success(f"Superseded note {note_id} → {canon} and re-indexed.")
        except Exception as e:
            st.error("Superseded note, but re-index failed.")
            st.exception(e)

    st.divider()

    # Manual patch (optional small edits)
    st.markdown("#### Patch fields (quick edit)")
    st.caption("This writes a note_updated event and re-indexes the note.")
    patch_title = st.text_input("Patch title", value=note.get("title",""))
    patch_symptom = st.text_input("Patch symptom", value=note.get("symptom",""))
    patch_alarms = st.text_input("Patch alarms", value=note.get("alarms",""))
    patch_fix = st.text_area("Patch fix", value=note.get("fix",""), height=100)
    patch_ver = st.text_area("Patch verification", value=note.get("verification",""), height=80)
    patch_context = st.text_input("Patch context", value=note.get("context",""))
    patch_narr = st.text_area("Patch narrative", value=note.get("narrative",""), height=120)

    if st.button("Save patch"):
        patch = {
            "title": patch_title,
            "symptom": patch_symptom,
            "alarms": patch_alarms,
            "fix": patch_fix,
            "verification": patch_ver,
            "context": patch_context,
            "narrative": patch_narr,
        }
        append_event({
            "type": "note_updated",
            "note_id": note_id,
            "updated_at": now_iso(),
            "patch": patch
        })

        note.update(patch)
        # Recompute fingerprint because retrieval text changed
        note["fingerprint"] = fingerprint_text(build_note_retrieval_text(note))
        st.session_state.notes_state[note_id] = note
        try:
            reindex_note(note, embed_model=st.session_state.embed_model)
            st.success(f"Patched note {note_id} and re-indexed.")
        except Exception as e:
            st.error("Patched note, but re-index failed.")
            st.exception(e)

    st.divider()
    if st.button("Reload notes from event log"):
        reload_notes_state()
        st.success("Reloaded notes state.")


# =======================
# Main App
# =======================
def main():
    st.set_page_config(page_title="Fab Tool Assistant", layout="wide")
    ensure_dirs()
    ensure_state()

    # Sidebar
    with st.sidebar:
        st.subheader("Settings")

        cols = st.columns([1, 1])
        with cols[0]:
            if st.button("Refresh models"):
                st.session_state.ollama_models = get_ollama_models()
        with cols[1]:
            st.caption("reads `ollama list`")

        models = st.session_state.ollama_models
        if models:
            st.caption("Detected models:")
            st.write(models)

        st.divider()

        st.session_state.mode = st.selectbox(
            "Mode",
            ["PDF Grounded", "Brainstorm"],
            index=0 if st.session_state.mode == "PDF Grounded" else 1
        )

        st.markdown("**Retrieval (PDF Grounded)**")
        top_k_notes = st.slider("TOP_K Notes", 0, 12, DEFAULT_TOP_K_NOTES, 1)
        top_k_spec = st.slider("TOP_K Spec", 0, 12, DEFAULT_TOP_K_SPEC, 1)
        max_turns = st.slider("Keep last N turns", 2, 12, DEFAULT_MAX_HISTORY_TURNS, 1)

        st.session_state.include_inactive_notes = st.checkbox(
            "Include inactive notes (deprecated/superseded) in retrieval",
            value=st.session_state.include_inactive_notes
        )

        st.divider()
        st.subheader("Models")
        if models:
            options = sorted(set(models))
            st.session_state.fast_model = st.selectbox(
                "FAST_MODEL (rewrite + memory)",
                options=options,
                index=options.index(st.session_state.fast_model) if st.session_state.fast_model in options else 0
            )
            st.session_state.answer_model = st.selectbox(
                "ANSWER_MODEL (final response)",
                options=options,
                index=options.index(st.session_state.answer_model) if st.session_state.answer_model in options else 0
            )
        else:
            st.session_state.fast_model = st.text_input("FAST_MODEL (rewrite + memory)", value=st.session_state.fast_model)
            st.session_state.answer_model = st.text_input("ANSWER_MODEL (final response)", value=st.session_state.answer_model)

        st.session_state.embed_model = st.text_input("EMBED_MODEL", value=st.session_state.embed_model)

        st.divider()
        st.subheader("Optional filters (notes)")
        st.caption("These filters apply to NOTE retrieval (metadata filtering).")
        st.session_state.filter_toolset = st.selectbox("Filter toolset", options=["(none)"] + list(TAXONOMY.keys()), index=0)

        if st.session_state.filter_toolset != "(none)":
            areas = list(TAXONOMY[st.session_state.filter_toolset].keys())
            st.session_state.filter_area = st.selectbox("Filter area", options=["(none)"] + areas, index=0)

            if st.session_state.filter_area != "(none)":
                modules = list(TAXONOMY[st.session_state.filter_toolset][st.session_state.filter_area].keys())
                if modules:
                    st.session_state.filter_module = st.selectbox("Filter module", options=["(none)"] + modules, index=0)
                else:
                    st.session_state.filter_module = "(none)"
            else:
                st.session_state.filter_module = "(none)"
        else:
            st.session_state.filter_area = "(none)"
            st.session_state.filter_module = "(none)"

        st.divider()
        st.subheader("Debug")
        st.session_state.debug_show_rewrite = st.checkbox("Show rewritten retrieval query", value=st.session_state.debug_show_rewrite)
        st.session_state.debug_show_chunks = st.checkbox("Show retrieved chunks", value=st.session_state.debug_show_chunks)
        st.session_state.debug_show_stats = st.checkbox("Show prompt size stats", value=st.session_state.debug_show_stats)

        st.divider()
        if st.button("Reset chat"):
            st.session_state.history = []
            st.session_state.memory_summary = ""
            st.rerun()

        if st.button("Reload notes state"):
            reload_notes_state()

        st.caption("Memory summary (internal)")
        st.write(st.session_state.memory_summary if st.session_state.memory_summary else "(empty)")

    st.title("Fab Tool Assistant")

    tab_chat, tab_notes, tab_manage = st.tabs(["Chat", "Notes", "Manage Notes"])

    # -------------------
    # Chat tab
    # -------------------
    with tab_chat:
        for msg in st.session_state.history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        user_q = st.chat_input("Ask about the spec, tribal fixes, or troubleshoot...")
        if user_q:
            st.session_state.history.append({"role": "user", "content": user_q})
            with st.chat_message("user"):
                st.markdown(user_q)

            with st.chat_message("assistant"):
                status = st.status("Thinking...", expanded=False)
                try:
                    retrieval_query = None
                    context = ""
                    debug_chunks: List[Dict[str, str]] = []

                    if st.session_state.mode == "PDF Grounded":
                        retrieval_query = rewrite_query(user_q, st.session_state.memory_summary, st.session_state.fast_model)

                        toolset = None if st.session_state.filter_toolset in ("(none)", "", None) else st.session_state.filter_toolset
                        area = None if st.session_state.filter_area in ("(none)", "", None) else st.session_state.filter_area
                        module = None if st.session_state.filter_module in ("(none)", "", None) else st.session_state.filter_module

                        context, debug_chunks = build_merged_context(
                            retrieval_query=retrieval_query,
                            embed_model=st.session_state.embed_model,
                            top_k_notes=top_k_notes,
                            top_k_spec=top_k_spec,
                            toolset=toolset,
                            area=area,
                            module=module,
                            include_inactive_notes=st.session_state.include_inactive_notes,
                        )

                    response = generate_answer(
                        user_q=user_q,
                        context=context,
                        memory_summary=st.session_state.memory_summary,
                        history=st.session_state.history,
                        max_turns=max_turns,
                        mode=st.session_state.mode,
                        answer_model=st.session_state.answer_model,
                    )

                    if st.session_state.mode == "PDF Grounded":
                        if st.session_state.debug_show_rewrite and retrieval_query:
                            st.markdown("**Debug: retrieval query**")
                            st.code(retrieval_query)

                        if st.session_state.debug_show_stats:
                            stats = approx_stats(context, st.session_state.history, st.session_state.memory_summary)
                            st.markdown("**Debug: prompt size stats (approx chars)**")
                            st.code(stats)

                        if st.session_state.debug_show_chunks:
                            st.markdown("**Debug: retrieved chunks (merged)**")
                            for i, item in enumerate(debug_chunks[:(top_k_notes + top_k_spec)], start=1):
                                meta = item.get("meta", {}) or {}
                                dist = item.get("distance", None)
                                dist_str = f"{dist:.4f}" if isinstance(dist, (float, int)) else "n/a"
                                src = item.get("source", "?")
                                if src == "spec":
                                    label = f"#{i} SPEC page {meta.get('page','?')} dist {dist_str}"
                                else:
                                    label = f"#{i} NOTE {meta.get('toolset','?')}>{meta.get('area','?')}>{meta.get('module','?')} status:{meta.get('status','?')} id:{meta.get('note_id','?')} dist {dist_str}"
                                st.markdown(f"**{label}**")
                                st.text_area(label="chunk", value=item.get("text", ""), height=150, label_visibility="collapsed")

                    st.markdown(response)
                    st.session_state.history.append({"role": "assistant", "content": response})

                    latest = st.session_state.history[-2:] if len(st.session_state.history) >= 2 else st.session_state.history
                    st.session_state.memory_summary = update_memory_summary(
                        st.session_state.memory_summary, latest, st.session_state.fast_model
                    )

                    status.update(label="Done", state="complete", expanded=False)

                except Exception as e:
                    status.update(label="Error", state="error", expanded=True)
                    st.exception(e)

    # -------------------
    # Notes tab
    # -------------------
    with tab_notes:
        notes_tab()
        st.divider()
        st.subheader("Local storage locations")
        st.code(
            f"Notes event log:\n  {NOTES_EVENTS_FILE}\n\nAttachments:\n  {ATTACH_DIR}\n\nVector DB:\n  {CHROMA_DIR} (collection: {NOTES_COLLECTION})"
        )
        st.subheader("How note processing works")
        st.write(
            "- Notes are stored as append-only events in `notes_events.jsonl`.\n"
            "- On save, the note is chunked + embedded + upserted into Chroma `case_notes`.\n"
            "- On deprecate/supersede/reactivate/patch, a new event is written and the note is re-indexed.\n"
            "- Retrieval defaults to ACTIVE notes only (toggle to include inactive)."
        )

    # -------------------
    # Manage Notes tab
    # -------------------
    with tab_manage:
        manage_notes_tab()


if __name__ == "__main__":
    main()