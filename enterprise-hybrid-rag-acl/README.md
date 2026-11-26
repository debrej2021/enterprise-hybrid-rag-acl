# Enterprise Hybrid RAG with Pre-Filtered ACLs

A reference architecture and Python implementation for **multi-tenant enterprise Retrieval-Augmented Generation (RAG)** that solves two common production failures:

1. **Exact-match blind spots** in pure vector search (SKUs, policy codes, ERP IDs, acronyms).
2. **Cross-tenant data leakage** caused by post-retrieval permission filtering.

## Architecture

```
User Query + UserContext (tenant_id, roles)
        │
        ▼
[1. Pre-Filtered ACL Gate]  <-- Filters corpus BEFORE scoring (zero leakage)
        │
        ├──► [2a. Dense Vector Search (Cosine)]
        │                                         ├──► [3. Reciprocal Rank Fusion (RRF)]
        └──► [2b. Sparse Lexical Search (BM25)]  ┘
                                                        │
                                                        ▼
                                            [4. Reranker & Parent-Child Expansion]
                                                        │
                                                        ▼
                                            [5. Grounded Response + Citation Spans]
```

## Key Design Decisions

* **Pre-Filtered ACLs over Post-Filtering:** Tenant and role checks execute *before* similarity scoring. An unauthorized document can never influence top-$k$ ranking or consume reranker budget.
* **Hybrid Retrieval (Dense + BM25 + RRF):** Dense embeddings capture semantic intent, while BM25 preserves exact matches for policy IDs (e.g., `POL-2026-409`) and ERP codes. RRF merges both ranked lists without fragile score normalization.
* **Parent-Child Indexing with Provenance:** Small child chunks are indexed for high-precision retrieval, while parent sections are returned for generation—paired with mandatory `CitationSpan` metadata (`doc_id`, `section`, `page`).

## Quickstart

```bash
python -m pytest -v
```
