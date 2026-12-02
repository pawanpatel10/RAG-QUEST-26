"""Tests for hallucination guardrails, read-only SQL tool, and grounded RAG."""

import pytest

from src.agent.guardrails import EvidenceItem, verify_answer_grounding
from src.api.main import (
    ChatRequest,
    agent as shared_agent,
    chat,
    get_documents,
    get_providers,
    health,
    serve_index,
)
from src.tools.log_tool import search_logs
from src.tools.sql_tool import run_readonly_sql, validate_readonly_sql


def test_sql_readonly_blocks_mutations():
    assert validate_readonly_sql("SELECT emp_id FROM employees LIMIT 5") == "SELECT emp_id FROM employees LIMIT 5"
    with pytest.raises(ValueError):
        validate_readonly_sql("DELETE FROM employees")
    with pytest.raises(ValueError):
        validate_readonly_sql("DROP TABLE employees")
    with pytest.raises(ValueError):
        validate_readonly_sql("SELECT * FROM employees; DROP TABLE employees")
    with pytest.raises(ValueError):
        validate_readonly_sql("PRAGMA writable_schema=ON")


def test_sql_tool_queries_real_db():
    res = run_readonly_sql("SELECT emp_id, name, role FROM employees WHERE emp_id = 'EMP-015'")
    assert res["row_count"] == 1
    assert res["rows"][0]["emp_id"] == "EMP-015"
    assert "[SQL: employees:EMP-015]" in res["citations"]


def test_log_tool_returns_line_citations():
    hits = search_logs("ExitCode", limit=5)
    # Even if ExitCode isn't in logs, let's search a known token like ingest-bom-01
    hits = search_logs("ingest-bom-01", limit=5)
    assert len(hits) > 0
    assert hits[0]["citation_id"].startswith("[LOG: ")


def test_guardrail_catches_fabricated_citation_and_entity():
    evidence = [
        EvidenceItem(
            citation_id="[DOC: MWI_Creator_Monetization_Policy_v4.pdf#p2]",
            source_type="pdf",
            title="Monetization Policy",
            text="Super-Crown carries a flat 10% platform fee and Partner split is 70/30.",
            score=0.9,
        )
    ]
    bad_answer = (
        "Super-Crown has a 10% platform fee [DOC: MWI_Creator_Monetization_Policy_v4.pdf#p2]. "
        "Employee EMP-999 approved a ₹999,000 bonus [DOC: Fake_Policy.pdf#p99]."
    )
    report = verify_answer_grounding(bad_answer, evidence)
    assert "[DOC: Fake_Policy.pdf#p99]" in report.invalid_citations
    assert "EMP-999" in report.ungrounded_entities
    assert report.status != "verified"


def test_guardrail_passes_grounded_answer():
    evidence = [
        EvidenceItem(
            citation_id="[DOC: MWI_Creator_Monetization_Policy_v4.pdf#p2]",
            source_type="pdf",
            title="Monetization Policy",
            text="Super-Crown carries a flat 10% platform fee and Partner split is 70/30.",
            score=0.9,
        )
    ]
    good_answer = (
        "Super-Crown gifts carry a flat 10% platform fee and the Partner split is 70/30 "
        "[DOC: MWI_Creator_Monetization_Policy_v4.pdf#p2]."
    )
    report = verify_answer_grounding(good_answer, evidence)
    assert report.status == "verified"
    assert report.invalid_citations == []
    assert report.ungrounded_entities == []


def test_agent_abstains_on_out_of_scope_query():
    resp = shared_agent.answer_question(
        "What is the exact price of Media Wave Interactive stock on NASDAQ in 2029?",
        provider="extractive",
    )
    assert resp.verification.status == "abstained"


def test_agent_grounded_answer_on_mwi_pdfs():
    resp = shared_agent.answer_question(
        "What is the platform fee for Super-Crown gifts and the Partner ad revenue split?",
        provider="extractive",
        enabled_sources=["documents"],
    )
    assert resp.verification.status == "verified"
    assert len(resp.verification.valid_citations) >= 1
    assert any(c.startswith("[DOC: ") for c in resp.verification.valid_citations)
    assert "[DOC:" not in resp.answer
    assert ".pdf" not in resp.answer.lower()


def test_agent_answers_multihop_q3_payout_onboarding_query():
    resp = shared_agent.answer_question(
        "Which creator received a major Q3 payout despite failing mandatory onboarding requirements? How much was paid, and who approved it?",
        provider="extractive",
    )
    assert resp.verification.status == "verified"
    assert "AetherStream" in resp.answer or "CR-208" in resp.answer
    assert "Priya Sharma" in resp.answer or "EMP-040" in resp.answer
    assert "[SQL:" not in resp.answer
    assert "[DOC:" not in resp.answer


def test_agent_preserves_docs_alongside_logs_for_s3_exposure():
    resp = shared_agent.answer_question(
        "Which cloud storage bucket caused the PII and SDK exposure? What files were inside it, and which security standard did it violate?",
        provider="extractive",
    )
    cits = [e.citation_id for e in resp.evidence]
    assert any("Cloud_Configuration_Standard.pdf" in c for c in cits)
    assert any("cloud_acl_audit.json" in c for c in cits)


def test_query_decomposition_splits_compound_questions():
    sub = shared_agent._decompose_query(
        "Which cloud storage bucket caused the exposure? What files were inside it, and which security standard did it violate?"
    )
    assert len(sub) == 3
    assert any("security standard" in s.lower() for s in sub)


def test_fastapi_endpoints():
    h = health()
    assert h["status"] == "ok"
    assert h["index_ready"] is True

    p = get_providers()
    ids = [item["id"] for item in p["providers"]]
    assert "extractive" in ids and "gemini" in ids and "groq" in ids

    docs = get_documents()
    assert docs["db_exists"] is True
    assert len(docs["documents"]) >= 25

    page = serve_index()
    assert page.status_code == 200

    body = chat(
        ChatRequest(
            question="What caused INC-2026-020 on ingest-bom-03?",
            provider="extractive",
            enabled_sources=["documents", "sql", "logs"],
        )
    )
    assert body["verification"]["status"] in {"verified", "partially_grounded"}
    assert len(body["evidence"]) > 0
