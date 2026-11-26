from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Sequence

import numpy as np

from src.acl_filter import prefilter_by_acl
from src.models import CitationSpan, DocumentChunk, GroundedAnswer, RetrievalResult, UserContext

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_-]+")


def tokenize(text: str) -> List[str]:
    """Preserve alphanumeric IDs, SKUs, and hyphenated policy codes."""
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom == 0.0:
        return 0.0
    return float(np.dot(va, vb) / denom)


def _bm25_scores(
    query_tokens: List[str],
    docs_tokens: List[List[str]],
    k1: float = 1.5,
    b: float = 0.75,
) -> List[float]:
    n_docs = len(docs_tokens)
    if n_docs == 0:
        return []

    avgdl = sum(len(d) for d in docs_tokens) / n_docs or 1.0
    df: Counter[str] = Counter()
    for tokens in docs_tokens:
        df.update(set(tokens))

    scores: List[float] = []
    for tokens in docs_tokens:
        tf = Counter(tokens)
        dl = len(tokens)
        score = 0.0
        for q in query_tokens:
            if q not in tf:
                continue
            idf = math.log(1.0 + (n_docs - df[q] + 0.5) / (df[q] + 0.5))
            freq = tf[q]
            num = freq * (k1 + 1.0)
            den = freq + k1 * (1.0 - b + b * (dl / avgdl))
            score += idf * (num / den)
        scores.append(score)
    return scores


def _rerank_score(query_tokens: List[str], chunk_text: str, rrf_score: float) -> float:
    """Lightweight deterministic reranker combining RRF with exact-term coverage."""
    if not query_tokens:
        return rrf_score
    doc_terms = set(tokenize(chunk_text))
    coverage = sum(1 for t in set(query_tokens) if t in doc_terms) / len(set(query_tokens))
    return round(rrf_score + 0.02 * coverage, 6)


class HybridEnterpriseRetriever:
    """
    Production-oriented hybrid retriever:
    Pre-filtered ACLs -> Dense + BM25 -> RRF -> Rerank -> Parent-Child Provenance.
    """

    def __init__(self, corpus: List[DocumentChunk], rrf_k: int = 60) -> None:
        self.corpus = corpus
        self.rrf_k = rrf_k

    def retrieve(
        self,
        query: str,
        query_embedding: List[float],
        user: UserContext,
        top_k: int = 3,
    ) -> GroundedAnswer:
        eligible = prefilter_by_acl(self.corpus, user)
        if not eligible:
            return GroundedAnswer(
                query=query,
                tenant_id=user.tenant_id,
                results=[],
                insufficient_evidence=True,
                note="No authorized documents matched caller tenant and role context.",
            )

        query_tokens = tokenize(query)
        docs_tokens = [tokenize(c.text) for c in eligible]

        dense_scores = [_cosine_similarity(query_embedding, c.embedding) for c in eligible]
        sparse_scores = _bm25_scores(query_tokens, docs_tokens)

        dense_order = sorted(
            range(len(eligible)), key=lambda i: dense_scores[i], reverse=True
        )
        sparse_order = sorted(
            range(len(eligible)), key=lambda i: sparse_scores[i], reverse=True
        )

        rrf_scores: Dict[int, float] = {i: 0.0 for i in range(len(eligible))}
        for rank, idx in enumerate(dense_order, start=1):
            rrf_scores[idx] += 1.0 / (self.rrf_k + rank)
        for rank, idx in enumerate(sparse_order, start=1):
            if sparse_scores[idx] > 0.0:
                rrf_scores[idx] += 1.0 / (self.rrf_k + rank)

        ranked_indices = sorted(
            range(len(eligible)), key=lambda i: rrf_scores[i], reverse=True
        )[:top_k]

        results: List[RetrievalResult] = []
        for idx in ranked_indices:
            chunk = eligible[idx]
            rrf = round(rrf_scores[idx], 6)
            rerank = _rerank_score(query_tokens, chunk.text, rrf)
            results.append(
                RetrievalResult(
                    chunk_id=chunk.chunk_id,
                    rrf_score=rrf,
                    rerank_score=rerank,
                    parent_text=chunk.parent_text,
                    citation=CitationSpan(
                        doc_id=chunk.doc_id,
                        chunk_id=chunk.chunk_id,
                        section=chunk.section,
                        page=chunk.page,
                    ),
                )
            )

        results.sort(key=lambda r: r.rerank_score, reverse=True)
        return GroundedAnswer(
            query=query,
            tenant_id=user.tenant_id,
            results=results,
            insufficient_evidence=len(results) == 0,
        )
