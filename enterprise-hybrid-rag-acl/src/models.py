from __future__ import annotations

from typing import List, Optional
from pydantic import BaseModel, Field


class UserContext(BaseModel):
    """Authenticated caller identity used for pre-filtered ACL enforcement."""

    user_id: str
    tenant_id: str
    roles: List[str] = Field(default_factory=list)


class DocumentChunk(BaseModel):
    """Indexed child chunk linked to a parent section and access-control metadata."""

    chunk_id: str
    doc_id: str
    parent_id: str
    tenant_id: str
    allowed_roles: List[str]
    section: str
    page: int
    text: str
    parent_text: str
    embedding: List[float]


class CitationSpan(BaseModel):
    """Verifiable provenance pointer attached to every retrieved context block."""

    doc_id: str
    chunk_id: str
    section: str
    page: int


class RetrievalResult(BaseModel):
    """Ranked retrieval output with fused RRF score, rerank score, and citation."""

    chunk_id: str
    rrf_score: float
    rerank_score: float
    parent_text: str
    citation: CitationSpan


class GroundedAnswer(BaseModel):
    """Structured response contract requiring explicit source citations."""

    query: str
    tenant_id: str
    results: List[RetrievalResult]
    insufficient_evidence: bool = False
    note: Optional[str] = None
