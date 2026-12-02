"""Build and persist Hybrid FAISS + BM25 index for MWI documents and comms."""

from __future__ import annotations

import json
import pickle
import re
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import faiss

from src.config import settings
from src.ingestion.comms_loader import load_email_chunks, load_slack_chunks
from src.ingestion.doc_loader import DocumentChunk, load_all_documents


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize preserving IDs like EMP-015, CR-173, PG_ERR_4092, INC-2026-020."""
    return re.findall(r"[a-z0-9]+(?:[-_][a-z0-9]+)*", text.lower())


def build_index(include_comms: bool = True, force: bool = False) -> dict[str, Any]:
    """Build FAISS + BM25 indexes and save them to storage_dir."""
    storage_dir: Path = settings.storage_dir
    storage_dir.mkdir(parents=True, exist_ok=True)

    chunks_path = storage_dir / "chunks.jsonl"
    faiss_path = storage_dir / "faiss.index"
    bm25_path = storage_dir / "bm25.pkl"
    manifest_path = storage_dir / "manifest.json"

    if (
        not force
        and chunks_path.exists()
        and faiss_path.exists()
        and bm25_path.exists()
        and manifest_path.exists()
    ):
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    doc_dirs = [settings.documents_dir, settings.emails_dir / "attachments"]
    chunks: list[DocumentChunk] = load_all_documents(
        doc_dirs,
        chunk_size=settings.chunk_size,
        overlap=settings.chunk_overlap,
    )

    if include_comms:
        chunks.extend(
            load_email_chunks(
                settings.emails_dir,
                chunk_size=settings.chunk_size,
                overlap=settings.chunk_overlap,
            )
        )
        chunks.extend(load_slack_chunks(settings.slack_dir))

    if not chunks:
        raise RuntimeError(f"No chunks found under dataset dir: {settings.dataset_dir}")

    # Enrich embedding input slightly with file/citation context for better semantic matching
    texts_to_embed = [
        f"{c.citation_id} {c.section_title}\n{c.text}" for c in chunks
    ]

    print(f"[index_builder] Loaded {len(chunks)} chunks. Loading embedding model {settings.embedding_model}...", flush=True)
    try:
        model = SentenceTransformer(settings.embedding_model, local_files_only=True)
    except Exception:
        model = SentenceTransformer(settings.embedding_model)
    print(f"[index_builder] Encoding {len(texts_to_embed)} chunks...", flush=True)
    embeddings = model.encode(
        texts_to_embed,
        batch_size=32,
        show_progress_bar=False,
        normalize_embeddings=True,
    )
    embeddings = np.asarray(embeddings, dtype="float32")
    print("[index_builder] Writing FAISS and BM25 indexes...", flush=True)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    faiss.write_index(index, str(faiss_path))

    tokenized_corpus = [tokenize_for_bm25(t) for t in texts_to_embed]
    bm25 = BM25Okapi(tokenized_corpus)
    with open(bm25_path, "wb") as f:
        pickle.dump({"bm25": bm25, "tokenized_corpus": tokenized_corpus}, f)

    with open(chunks_path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")

    counts_by_type: dict[str, int] = {}
    unique_files: set[str] = set()
    for c in chunks:
        counts_by_type[c.source_type] = counts_by_type.get(c.source_type, 0) + 1
        unique_files.add(c.source_file)

    manifest = {
        "total_chunks": len(chunks),
        "unique_files": len(unique_files),
        "counts_by_type": counts_by_type,
        "embedding_model": settings.embedding_model,
        "include_comms": include_comms,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    info = build_index(include_comms=True, force=True)
    print(json.dumps(info, indent=2))
