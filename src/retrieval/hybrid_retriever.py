"""Hybrid FAISS + BM25 retriever with RRF fusion and Cross-Encoder reranking."""

from __future__ import annotations

import json
import math
import pickle
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer
import faiss

from src.config import settings
from src.ingestion.index_builder import build_index, tokenize_for_bm25

EXACT_ID_RE = re.compile(r"\b(?:EMP|CR|AG|PRJ|TXN|PAY|INC|EM|SL|PERM|STR|OV|VWR)-\d+\b", re.I)


@dataclass
class RetrievedChunk:
    """Retrieved chunk with similarity and reranker scores."""

    chunk_id: str
    citation_id: str
    source_type: str
    source_file: str
    location: str
    section_title: str
    text: str
    dense_score: float
    bm25_score: float
    rrf_score: float
    rerank_score: float
    final_score: float

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "citation_id": self.citation_id,
            "source_type": self.source_type,
            "source_file": self.source_file,
            "location": self.location,
            "section_title": self.section_title,
            "text": self.text,
            "dense_score": round(self.dense_score, 4),
            "bm25_score": round(self.bm25_score, 4),
            "rrf_score": round(self.rrf_score, 4),
            "rerank_score": round(self.rerank_score, 4),
            "final_score": round(self.final_score, 4),
        }


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


class HybridRetriever:
    """Thread-safe hybrid retriever over MWI documents and communications."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loaded = False
        self._chunks: list[dict] = []
        self._faiss_index = None
        self._bm25 = None
        self._embed_model: SentenceTransformer | None = None
        self._reranker: CrossEncoder | None = None
        self._reranker_failed = False

    def ensure_loaded(self, force_reload: bool = False) -> None:
        with self._lock:
            if self._loaded and not force_reload:
                return
            storage: Path = settings.storage_dir
            chunks_path = storage / "chunks.jsonl"
            faiss_path = storage / "faiss.index"
            bm25_path = storage / "bm25.pkl"

            if not (chunks_path.exists() and faiss_path.exists() and bm25_path.exists()):
                build_index(include_comms=True, force=False)

            with open(chunks_path, "r", encoding="utf-8") as f:
                self._chunks = [json.loads(line) for line in f if line.strip()]

            self._faiss_index = faiss.read_index(str(faiss_path))
            with open(bm25_path, "rb") as f:
                bm25_data = pickle.load(f)
                self._bm25 = bm25_data["bm25"]

            if self._embed_model is None:
                try:
                    self._embed_model = SentenceTransformer(settings.embedding_model, local_files_only=True)
                except Exception:
                    self._embed_model = SentenceTransformer(settings.embedding_model)

            if settings.use_reranker and self._reranker is None and not self._reranker_failed:
                try:
                    try:
                        self._reranker = CrossEncoder(settings.reranker_model, local_files_only=True)
                    except Exception:
                        self._reranker = CrossEncoder(settings.reranker_model)
                except Exception:
                    self._reranker_failed = True
                    self._reranker = None

            self._loaded = True

    def list_documents(self) -> list[dict]:
        """Return unique indexed files and their chunk counts."""
        self.ensure_loaded()
        summary: dict[str, dict] = {}
        for ch in self._chunks:
            key = ch["source_file"]
            if key not in summary:
                summary[key] = {
                    "source_file": key,
                    "source_type": ch["source_type"],
                    "chunks": 0,
                }
            summary[key]["chunks"] += 1
        return sorted(summary.values(), key=lambda x: (x["source_type"], x["source_file"]))

    def retrieve(
        self,
        query: str,
        source_types: Iterable[str] | None = None,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Run Hybrid Dense + BM25 + RRF + CrossEncoder reranking."""
        self.ensure_loaded()
        if not query.strip() or not self._chunks:
            return []

        allowed_types = {s.lower() for s in source_types} if source_types else None
        k_candidates = max(settings.top_k_retrieval * 3, 30)
        k_final = top_k or settings.top_k_context

        # 1. Dense search via FAISS
        q_vec = self._embed_model.encode([query], normalize_embeddings=True)
        q_vec = np.asarray(q_vec, dtype="float32")
        dense_scores_arr, dense_idxs_arr = self._faiss_index.search(
            q_vec, min(k_candidates, len(self._chunks))
        )

        dense_rank: dict[int, int] = {}
        dense_score_map: dict[int, float] = {}
        rank_counter = 1
        for idx, score in zip(dense_idxs_arr[0], dense_scores_arr[0]):
            if idx < 0:
                continue
            if allowed_types and self._chunks[idx]["source_type"].lower() not in allowed_types:
                continue
            dense_rank[int(idx)] = rank_counter
            dense_score_map[int(idx)] = float(score)
            rank_counter += 1

        # 2. Sparse search via BM25
        q_tokens = tokenize_for_bm25(query)
        bm25_raw = self._bm25.get_scores(q_tokens) if q_tokens else np.zeros(len(self._chunks))
        bm25_sorted_idxs = np.argsort(bm25_raw)[::-1]

        bm25_rank: dict[int, int] = {}
        bm25_score_map: dict[int, float] = {}
        bm25_max = float(bm25_raw[bm25_sorted_idxs[0]]) if len(bm25_sorted_idxs) > 0 else 0.0
        rank_counter = 1
        for idx in bm25_sorted_idxs:
            if len(bm25_rank) >= k_candidates:
                break
            score = float(bm25_raw[idx])
            if score <= 0:
                break
            if allowed_types and self._chunks[idx]["source_type"].lower() not in allowed_types:
                continue
            bm25_rank[int(idx)] = rank_counter
            bm25_score_map[int(idx)] = score / bm25_max if bm25_max > 0 else 0.0
            rank_counter += 1

        # 3. Reciprocal Rank Fusion + Exact ID / Filename boost
        exact_ids = [m.lower() for m in EXACT_ID_RE.findall(query)]
        candidate_indices = set(dense_rank.keys()) | set(bm25_rank.keys())
        if not candidate_indices:
            return []

        rrf_scores: dict[int, float] = {}
        for idx in candidate_indices:
            score = 0.0
            if idx in dense_rank:
                score += 1.0 / (60.0 + dense_rank[idx])
            if idx in bm25_rank:
                score += 1.0 / (60.0 + bm25_rank[idx])

            chunk = self._chunks[idx]
            haystack = f"{chunk['source_file']} {chunk['citation_id']} {chunk['text']}".lower()
            for eid in exact_ids:
                if eid in haystack:
                    score += 0.025
            if chunk["source_file"].lower().replace(".pdf", "") in query.lower():
                score += 0.03
            rrf_scores[idx] = score

        top_candidates = sorted(
            candidate_indices, key=lambda i: rrf_scores[i], reverse=True
        )[: settings.top_k_retrieval]

        # 4. Cross-Encoder Reranking (if enabled & loaded)
        rerank_map: dict[int, float] = {}
        if self._reranker is not None and top_candidates:
            pairs = [
                (query, f"{self._chunks[i]['citation_id']} {self._chunks[i]['text']}")
                for i in top_candidates
            ]
            raw_logits = self._reranker.predict(pairs)
            for idx, logit in zip(top_candidates, raw_logits):
                rerank_map[idx] = _sigmoid(float(logit))

        results: list[RetrievedChunk] = []
        for idx in top_candidates:
            ch = self._chunks[idx]
            d_score = max(0.0, dense_score_map.get(idx, 0.0))
            b_score = bm25_score_map.get(idx, 0.0)
            r_score = rrf_scores[idx]
            ce_score = rerank_map.get(idx, 0.0)

            if self._reranker is not None:
                # Balance CrossEncoder with normalized dense and BM25 signals so multi-hop queries aren't over-penalized
                dense_norm = max(0.0, (d_score - 0.55) / 0.45)
                final_score = 0.55 * ce_score + 0.30 * dense_norm + 0.15 * b_score
            else:
                dense_norm = max(0.0, (d_score - 0.50) / 0.50)
                final_score = 0.60 * dense_norm + 0.40 * b_score

            # Preserve exact ID match strength against overly harsh cross-encoder drop
            if exact_ids:
                haystack = f"{ch['citation_id']} {ch['text']}".lower()
                if any(eid in haystack for eid in exact_ids):
                    final_score = max(final_score, 0.55)

            results.append(
                RetrievedChunk(
                    chunk_id=ch["chunk_id"],
                    citation_id=ch["citation_id"],
                    source_type=ch["source_type"],
                    source_file=ch["source_file"],
                    location=ch["location"],
                    section_title=ch["section_title"],
                    text=ch["text"],
                    dense_score=d_score,
                    bm25_score=b_score,
                    rrf_score=r_score,
                    rerank_score=ce_score,
                    final_score=final_score,
                )
            )

        results.sort(key=lambda r: r.final_score, reverse=True)
        return results[:k_final]
