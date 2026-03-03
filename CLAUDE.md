# llama_pdf_rag: Project Context & Rules

## Project Overview
A Retrieval-Augmented Generation (RAG) system using **Ollama** for local LLM inference and embeddings, designed to parse and query local PDF documents.
- **Location:** `C:\llama_pdf_rag`
- **Stack:** Python, Ollama, PyPDF2/LangChain (or LlamaIndex), Portkey (Gateway).

## Model Usage Strategy (CRITICAL)
To optimize costs and reasoning quality via Portkey:
1. **Architecting (Opus):** Always start a new feature or complex bug fix in **Opus**. Use it to write plans, design schemas, and review logic.
2. **Implementation (Sonnet):** Once a `plan.md` or clear instruction set exists, switch to Sonnet using `/model sonnet` for coding, boilerplate, and unit tests.
3. **Token Conservation:** - Run `/clear` after finishing a major planning phase to reset chat context while keeping file progress.
   - Use `/context` frequently to monitor token usage.

## Development Workflow
- **Environment:** Always use the local Python virtual environment (`.venv`).
- **Initialization:** Run `/init` if significant file structure changes occur to update Claude's internal map.
- **Coding Style:** Follow PEP 8. Use type hints for all function signatures.
- **Testing:** Verify Ollama is running locally (`ollama list`) before executing RAG scripts.

## Common Commands
- **Activate Venv:** `.\.venv\Scripts\Activate.ps1`
- **Run RAG:** `python main.py`
- **Ingest PDFs:** `python ingest.py --path ./data`
- **Claude Status:** `/status` (Check current model and Portkey connection)
- **Model Switch:** `/model sonnet` or `/model opus`

## Project Architecture
- `/data`: Storage for source PDF files.
- `/vector_store`: Local database (FAISS/Chroma) for embeddings.
- `ingest.py`: Script for PDF parsing, chunking, and embedding generation.
- `query.py`: Interface for retrieving context and generating answers via Ollama.

## Knowledge Retrieval & Grounding Rules
- **Source Prioritization:** When a user prompts, always search both `Tribal Knowledge Notes` (metadata-rich) and `PDF RAG Storage` simultaneously.
- **Note Recall:** Tribal knowledge notes should be treated as "High Authority" context. If a prompt aligns with note metadata, prioritize that over general PDF content.
- **Citations:** Every claim must be cited. 
  - Format: `[Source: PDF Name, Page X]` or `[Note: Metadata Tag]`.
- **Hallucination Guardrails:** - If the answer is not in the RAG or Notes, state: "I cannot find this in the local storage." 
  - Do not use general training data to answer specific project questions unless explicitly asked to "Reason beyond the context."
- **Persona & Safety:** Act as a knowledgeable assistant focused on the local dataset. Always include a disclaimer: *"I am an AI; please verify critical technical steps before implementation."*