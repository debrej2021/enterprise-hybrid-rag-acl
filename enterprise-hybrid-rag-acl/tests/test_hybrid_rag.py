from __future__ import annotations

import unittest

from src.hybrid_retriever import HybridEnterpriseRetriever
from src.models import DocumentChunk, UserContext


def _sample_corpus() -> list[DocumentChunk]:
    return [
        DocumentChunk(
            chunk_id="c-1",
            doc_id="DOC-FIN-01",
            parent_id="p-1",
            tenant_id="acme",
            allowed_roles=["finance", "director"],
            section="Refund Policy POL-2026-409",
            page=4,
            text="Policy POL-2026-409 governs automated ERP refund thresholds above $5,000.",
            parent_text="Full Section 4: Policy POL-2026-409 requires dual approval for ERP refunds above $5,000.",
            embedding=[0.2, 0.8, 0.1],
        ),
        DocumentChunk(
            chunk_id="c-2",
            doc_id="DOC-GEN-02",
            parent_id="p-2",
            tenant_id="acme",
            allowed_roles=["engineering", "director"],
            section="Cloud Deployment Runbook",
            page=2,
            text="Standard blue-green deployment guidelines for Kubernetes services.",
            parent_text="Full Section 2: Standard blue-green deployment guidelines for Kubernetes services on AWS.",
            embedding=[0.95, 0.1, 0.1],
        ),
        DocumentChunk(
            chunk_id="c-3",
            doc_id="DOC-SEC-99",
            parent_id="p-3",
            tenant_id="globex",
            allowed_roles=["director"],
            section="Globex Confidential M&A",
            page=1,
            text="Policy POL-2026-409 secret acquisition terms for Globex.",
            parent_text="Confidential Globex acquisition memo.",
            embedding=[1.0, 0.0, 0.0],
        ),
    ]


class TestHybridEnterpriseRAG(unittest.TestCase):
    def test_prefiltered_acl_blocks_cross_tenant_leakage(self) -> None:
        retriever = HybridEnterpriseRetriever(_sample_corpus())
        acme_eng = UserContext(user_id="u1", tenant_id="acme", roles=["engineering"])

        answer = retriever.retrieve(
            query="POL-2026-409",
            query_embedding=[1.0, 0.0, 0.0],
            user=acme_eng,
            top_k=5,
        )

        doc_ids = {r.citation.doc_id for r in answer.results}
        self.assertNotIn("DOC-SEC-99", doc_ids)
        self.assertNotIn("DOC-FIN-01", doc_ids)
        self.assertEqual(doc_ids, {"DOC-GEN-02"})

    def test_bm25_rrf_rescues_exact_policy_code_match(self) -> None:
        retriever = HybridEnterpriseRetriever(_sample_corpus())
        acme_director = UserContext(user_id="u2", tenant_id="acme", roles=["director"])

        answer = retriever.retrieve(
            query="What does POL-2026-409 require?",
            query_embedding=[0.9, 0.2, 0.1],
            user=acme_director,
            top_k=2,
        )

        self.assertEqual(len(answer.results), 2)
        self.assertEqual(answer.results[0].citation.doc_id, "DOC-FIN-01")
        self.assertIn("Full Section 4:", answer.results[0].parent_text)
        self.assertEqual(answer.results[0].citation.page, 4)

    def test_no_authorized_docs_returns_insufficient_evidence(self) -> None:
        retriever = HybridEnterpriseRetriever(_sample_corpus())
        guest = UserContext(user_id="u3", tenant_id="initech", roles=["guest"])

        answer = retriever.retrieve(
            query="POL-2026-409",
            query_embedding=[0.2, 0.8, 0.1],
            user=guest,
        )

        self.assertTrue(answer.insufficient_evidence)
        self.assertEqual(answer.results, [])


if __name__ == "__main__":
    unittest.main()
