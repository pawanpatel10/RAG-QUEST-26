# RAG-Quest 26 — Hallucination-Resistant Enterprise RAG Agent

A grounded, citation-verified RAG chatbot built for the **Media Wave Interactive Pvt. Ltd. (`mwi_dataset`)** enterprise dataset (`https://github.com/Application-Club-MNNIT/mwi_dataset`), powered by **FastAPI**, **Hybrid FAISS + BM25 + Cross-Encoder Retrieval**, **Read-only Enterprise Tools**, and **Multi-Layer Hallucination Guardrails**.

---

## Anti-Hallucination Architecture

1. **Hybrid Retrieval (`BAAI/bge-small-en-v1.5` + `BM25Okapi` + RRF + `CrossEncoder` Reranking)**
   - Preserves exact page numbers (`[DOC: <filename>#p<page>]`) for PDFs and section tags (`#s<section>`) for DOCX/MD/TXT.
   - Sparse BM25 + Exact ID boosting ensures identifiers like `EMP-015`, `CR-173`, `INC-2026-020`, `PG_ERR_4092`, and `ExitCode 137` are never missed.
2. **Read-Only Enterprise Investigation Tools**
   - **SQLite (`mwi_enterprise.db`)**: Opened in strict URI read-only mode (`?mode=ro`) with SQL keyword validation blocking any mutations (`INSERT`/`UPDATE`/`DELETE`/`DROP`/`PRAGMA`), returning `[SQL: <table>:<pk>]` citations.
   - **Logs (`logs/*`)**: Line-numbered log search returning `[LOG: <filename>:<line_number>]`.
   - **Comms (`emails/` & `slack/`)**: Direct search returning `[EMAIL: EM-xxxx]` and `[SLACK: SL-xxxx]`.
3. **Pre-Generation Abstention Gate**
   - If no retrieved evidence exceeds `MIN_RETRIEVAL_SCORE`, the agent cleanly abstains instead of guessing.
4. **Post-Generation Citation & Entity Verification + Self-Correction Repair**
   - Audits every citation tag, entity ID (`EMP-xxx`, `CR-xxx`, etc.), and numeric figure against retrieved evidence.
   - Triggers a grounding-repair pass if unsupported claims or fabricated citations appear, and strips any remaining unverified citation tags.

---

## Free LLM Provider Options

You can run the agent completely free using any of these backends (selectable in the Web UI or `.env`):

| Provider | Cost | Setup |
| :--- | :--- | :--- |
| **`extractive`** (default) | **100% Free & Offline** | No API key required. Deterministic grounded extraction with exact citations. |
| **`gemini`** | **Free Tier** | Get a free API key at Google AI Studio (`GEMINI_API_KEY`). |
| **`groq`** | **Free Tier** | Fast Llama 3.3 70B inference (`GROQ_API_KEY`). |
| **`openrouter`** | **Free Tier** | Use `:free` models (`OPENROUTER_API_KEY`). |
| **`ollama`** | **100% Free & Local** | Run `ollama serve` locally (e.g. `llama3.2`, `qwen2.5:7b`). |

Local embeddings (`BAAI/bge-small-en-v1.5`) and reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`) always run locally for free.

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Clone the MWI dataset into data/mwi_dataset (if not already present)
git clone https://github.com/Application-Club-MNNIT/mwi_dataset data/mwi_dataset

# 3. Copy environment template (optional if using Offline Extractive or UI API key input)
cp .env.example .env

# 4. Build the hybrid FAISS + BM25 index
python -m src.ingestion.index_builder

# 5. Start the FastAPI backend & Web UI
uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in your browser.

---

## Running Tests

```bash
pytest -v
```
