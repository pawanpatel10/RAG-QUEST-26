"""Hallucination-resistant Agentic RAG orchestrator."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from src.agent.guardrails import (
    EvidenceItem,
    VerificationReport,
    build_abstention_answer,
    strip_invalid_citations,
    verify_answer_grounding,
)
from src.agent.llm_client import LLMConfig, call_llm, resolve_llm_config
from src.config import settings
from src.retrieval.hybrid_retriever import HybridRetriever
from src.tools.comms_tool import search_emails, search_slack
from src.tools.log_tool import search_logs
from src.tools.sql_tool import get_database_schema, run_readonly_sql

SYSTEM_GROUNDING_PROMPT = """You are the MWI Enterprise Investigation & Documentation RAG Agent.
Your #1 rule is ZERO HALLUCINATION. Follow these strict rules:
1. Answer ONLY using facts explicitly present in the provided EVIDENCE items below.
2. Give a clear, helpful answer with brief supporting detail: write a short 1–2 sentence direct summary followed by 2–4 concise bullet points explaining the key details (who, what, amounts, rules, or cause) with **bold** highlights. Never reply with just a single word, bare ID, or bare number.
3. Do NOT mention document filenames, file extensions (`.pdf`, `.docx`, `.md`, `.txt`, `.log`, `.csv`, `.json`), or database table names in your prose sentences.
4. For internal grounding verification, append the exact inline citation tag copied verbatim from EVIDENCE at the end of each factual claim using these formats (they will be verified and hidden before display):
   - [DOC: <filename>#p<page>] or [DOC: <filename>#s<section>]
   - [SQL: <table>:<primary_key>]
   - [LOG: <filename>:<line_number>]
   - [EMAIL: <email_id>]
   - [SLACK: <message_id>]
5. NEVER invent, extrapolate, or assume facts, numbers, names, or citations not present in EVIDENCE.
6. If the evidence is insufficient or does not answer part of the question, explicitly state what is missing rather than guessing.
"""

AGENT_PLANNER_PROMPT = """You are an investigative RAG planner for Media Wave Interactive Pvt. Ltd. (MWI).
You have access to these read-only tools to gather evidence before answering:
- search_docs(query): Hybrid semantic + keyword search over company PDFs, DOCX, MD, TXT documents.
- run_sql(query): Read-only SQLite SELECT query against mwi_enterprise.db. Schema:
{schema}
- search_logs(query, log_file): Search log files (auth_access.log, cloud_acl_audit.json, gifting_events.csv, moderation_audit.log, payment_gateway.csv, rtmp_ingest.log).
- search_emails(query): Search corporate emails (emails.json).
- search_slack(query): Search Slack messages (messages.json).

Allowed source groups for this query: {enabled_sources}

Decide whether you need to call ONE tool to gather missing evidence, OR if you have enough evidence to write the final grounded answer.
Respond with ONLY a single JSON object (no markdown fences):
To call a tool:
{{"action": "tool", "tool": "<tool_name>", "args": {{...}}, "reason": "<brief reason>"}}
To finish and answer:
{{"action": "final"}}
"""

QUERY_TOKEN_RE = re.compile(r"[a-zA-Z0-9_-]{3,}")
ID_LOOKUP_RE = re.compile(r"\b(EMP-\d+|CR-\d+|AG-\d+|PRJ-\d+|INC-\d+-\d+|TXN-\d+|PAY-\d+|EM-\d+|SL-\d+)\b", re.I)


@dataclass
class AgentResponse:
    answer: str
    verification: VerificationReport
    evidence: list[EvidenceItem] = field(default_factory=list)
    trace: list[dict[str, Any]] = field(default_factory=list)
    provider_used: str = "extractive"
    model_used: str = "deterministic-grounded-v1"

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "verification": self.verification.to_dict(),
            "evidence": [e.to_dict() for e in self.evidence],
            "trace": self.trace,
            "provider_used": self.provider_used,
            "model_used": self.model_used,
        }


class MWIRagAgent:
    """Agentic RAG pipeline combining Hybrid Retrieval, Read-only Tools, and Grounding Audit."""

    def __init__(self, retriever: HybridRetriever | None = None) -> None:
        self.retriever = retriever or HybridRetriever()

    def _decompose_query(self, question: str) -> list[str]:
        """Split compound multi-part questions into focused sub-queries (zero LLM calls)."""
        queries = [question]
        # Split on question marks or ', and which/what/who/how/when/where'
        parts = re.split(
            r"\?\s+|;\s+|,\s+and\s+(?=(?:which|what|who|how|when|where)\b)|\s+and\s+(?=(?:which|what|who)\b)",
            question,
            flags=re.IGNORECASE,
        )
        for p in parts:
            cleaned = p.strip(" ?.,;")
            if len(cleaned) >= 12 and cleaned.lower() != question.lower():
                queries.append(cleaned)
        # Deduplicate preserving order, max 3 queries total
        seen: set[str] = set()
        unique: list[str] = []
        for q in queries:
            k = q.lower()
            if k not in seen:
                seen.add(k)
                unique.append(q)
            if len(unique) >= 3:
                break
        return unique

    def _maybe_run_analytical_sql(
        self,
        question: str,
        llm_cfg: LLMConfig,
        enabled_sources: set[str],
        evidence_map: dict[str, EvidenceItem],
        trace: list[dict[str, Any]],
    ) -> None:
        """Run a single lightweight Text-to-SQL query for aggregation/counting questions."""
        if llm_cfg.provider == "extractive" or "sql" not in enabled_sources:
            return
        if any(ev.source_type == "sql" for ev in evidence_map.values()):
            return
        q_lower = question.lower()
        agg_triggers = (
            "how many", "total ", "count ", "sum ", "average", "avg ",
            "highest", "lowest", "most ", "top ", "revenue", "transactions",
        )
        if not any(t in q_lower for t in agg_triggers):
            return

        schema_text = get_database_schema()[:2200]
        sql_prompt = (
            "Write ONE valid read-only SQLite SELECT query to answer the quantitative part of this question.\n"
            "Return ONLY the raw SQL query (no markdown, no explanation). If the question is not answerable from the schema, reply NONE.\n\n"
            f"Schema:\n{schema_text}"
        )
        try:
            raw_sql = call_llm(
                [
                    {"role": "system", "content": sql_prompt},
                    {"role": "user", "content": question},
                ],
                llm_cfg,
                temperature=0.0,
                max_tokens=180,
            )
            cleaned = raw_sql.strip().strip("`").replace("sql\n", "").strip()
            if not cleaned or cleaned.upper() == "NONE":
                return
            res = run_readonly_sql(cleaned, max_rows=15)
            trace.append({"tool": "analytical_sql", "query": cleaned, "rows": res["row_count"]})
            for idx, row in enumerate(res["rows"]):
                cit = res["citations"][idx] if idx < len(res["citations"]) else f"[SQL: analytics:row_{idx+1}]"
                evidence_map[cit] = EvidenceItem(
                    citation_id=cit,
                    source_type="sql",
                    title="Analytical SQL Result",
                    text=json.dumps(row, ensure_ascii=False),
                    score=0.90,
                )
        except Exception as exc:
            trace.append({"tool": "analytical_sql", "skipped": str(exc)})

    def _source_types_for_docs(self, enabled_sources: set[str]) -> list[str]:
        types: list[str] = []
        if "documents" in enabled_sources:
            types.extend(["pdf", "docx", "md", "txt"])
        elif "pdfs_only" in enabled_sources:
            types.append("pdf")
        if "emails" in enabled_sources:
            types.append("email")
        if "slack" in enabled_sources:
            types.append("slack")
        return types

    def _auto_tool_lookup(
        self,
        question: str,
        enabled_sources: set[str],
        evidence_map: dict[str, EvidenceItem],
        trace: list[dict[str, Any]],
    ) -> None:
        """Deterministic ID & keyword cross-source lookup for enabled SQL/Logs/Emails/Slack."""
        ids = ID_LOOKUP_RE.findall(question)
        q_lower = question.lower()

        # 1. SQL auto-lookup for exact entity IDs or structured metric keywords
        if "sql" in enabled_sources:
            sql_queries: list[tuple[str, str]] = []
            for eid in ids[:3]:
                eu = eid.upper()
                if eu.startswith("EMP-"):
                    sql_queries.append(
                        ("Lookup employee & permissions", f"SELECT * FROM employees WHERE emp_id = '{eu}'")
                    )
                    sql_queries.append(
                        ("Lookup employee role permissions", f"SELECT * FROM role_permissions WHERE emp_id = '{eu}'")
                    )
                elif eu.startswith("CR-"):
                    sql_queries.append(
                        ("Lookup creator", f"SELECT * FROM creators WHERE creator_id = '{eu}'")
                    )
                    sql_queries.append(
                        ("Lookup channel status", f"SELECT * FROM channel_status WHERE creator_id = '{eu}'")
                    )
                    sql_queries.append(
                        ("Lookup DMCA strikes", f"SELECT * FROM dmca_strikes WHERE creator_id = '{eu}'")
                    )
                    sql_queries.append(
                        ("Lookup payouts", f"SELECT * FROM payouts WHERE creator_id = '{eu}' ORDER BY payout_id DESC LIMIT 10")
                    )
                elif eu.startswith("AG-"):
                    sql_queries.append(
                        ("Lookup agency", f"SELECT * FROM agencies WHERE agency_id = '{eu}'")
                    )
                elif eu.startswith("PRJ-"):
                    sql_queries.append(
                        ("Lookup project", f"SELECT * FROM projects WHERE project_id = '{eu}'")
                    )
                elif eu.startswith("INC-"):
                    sql_queries.append(
                        ("Lookup incident", f"SELECT * FROM incidents WHERE incident_id = '{eu}'")
                    )
                elif eu.startswith("TXN-"):
                    sql_queries.append(
                        ("Lookup transaction", f"SELECT * FROM transactions WHERE txn_id = '{eu}'")
                    )
                elif eu.startswith("PAY-"):
                    sql_queries.append(
                        ("Lookup payout", f"SELECT * FROM payouts WHERE payout_id = '{eu}'")
                    )

            if not sql_queries:
                if any(w in q_lower for w in ["incident", "sev-1", "sev-2", "outage", "breach"]):
                    sql_queries.append(("List incidents", "SELECT * FROM incidents ORDER BY detected_at DESC LIMIT 15"))
                if any(w in q_lower for w in ["project", "initiative", "roadmap", "deadline"]):
                    sql_queries.append(("List projects", "SELECT * FROM projects ORDER BY project_id LIMIT 15"))
                if any(w in q_lower for w in ["agency", "agencies", "commission"]):
                    sql_queries.append(("List agencies", "SELECT * FROM agencies ORDER BY agency_id"))
                if any(w in q_lower for w in ["fraud override", "fraud_override", "override"]):
                    sql_queries.append(("List fraud overrides", "SELECT * FROM fraud_overrides ORDER BY created_at DESC LIMIT 15"))
                if any(w in q_lower for w in ["dmca", "strike", "copyright"]):
                    sql_queries.append(("List DMCA strikes", "SELECT * FROM dmca_strikes ORDER BY issued_at DESC LIMIT 15"))
                if any(w in q_lower for w in ["throttle", "attenuation", "discovery_throttle"]):
                    sql_queries.append(
                        ("List throttled channels", "SELECT * FROM channel_status WHERE discovery_throttle_flag = 1")
                    )
                if any(w in q_lower for w in ["payout", "paid", "disbursement", "settlement"]):
                    if any(w in q_lower for w in ["kyc", "onboarding", "mandatory", "fail", "pending", "rejected", "unverified", "compliance", "exception", "despite"]):
                        sql_queries.append(
                            (
                                "Paid payouts with non-verified KYC",
                                "SELECT p.payout_id, c.creator_id, c.handle, c.tier, c.kyc_status, "
                                "p.gross_inr, p.net_inr, p.status, p.approved_by, "
                                "e.name AS approver_name, e.role AS approver_role, p.paid_at "
                                "FROM payouts p "
                                "JOIN creators c ON p.creator_id = c.creator_id "
                                "LEFT JOIN employees e ON p.approved_by = e.emp_id "
                                "WHERE c.kyc_status != 'VERIFIED' AND p.status = 'PAID' "
                                "ORDER BY p.gross_inr DESC LIMIT 10",
                            )
                        )
                    else:
                        sql_queries.append(
                            (
                                "Top creator payouts",
                                "SELECT p.payout_id, c.creator_id, c.handle, c.tier, c.kyc_status, "
                                "p.gross_inr, p.net_inr, p.status, p.approved_by, "
                                "e.name AS approver_name, p.paid_at "
                                "FROM payouts p "
                                "JOIN creators c ON p.creator_id = c.creator_id "
                                "LEFT JOIN employees e ON p.approved_by = e.emp_id "
                                "ORDER BY p.gross_inr DESC LIMIT 10",
                            )
                        )
                elif any(w in q_lower for w in ["kyc", "onboarding"]):
                    sql_queries.append(
                        (
                            "Creators with non-verified KYC",
                            "SELECT creator_id, handle, tier, kyc_status, agency_id, ad_split_pct "
                            "FROM creators WHERE kyc_status != 'VERIFIED' LIMIT 15",
                        )
                    )

            for label, sql in sql_queries[:5]:
                try:
                    res = run_readonly_sql(sql, max_rows=15)
                    trace.append({"tool": "run_sql", "reason": label, "query": sql, "rows": res["row_count"]})
                    for row in res["rows"]:
                        # Build citation from row
                        cits = []
                        for tbl, pk in [
                            ("employees", "emp_id"),
                            ("role_permissions", "perm_id"),
                            ("agencies", "agency_id"),
                            ("creators", "creator_id"),
                            ("channel_status", "creator_id"),
                            ("dmca_strikes", "strike_id"),
                            ("projects", "project_id"),
                            ("transactions", "txn_id"),
                            ("payouts", "payout_id"),
                            ("fraud_overrides", "override_id"),
                            ("incidents", "incident_id"),
                        ]:
                            if tbl in sql.lower() and pk in row and row[pk] is not None:
                                cits.append(f"[SQL: {tbl}:{row[pk]}]")
                                break
                        cit = cits[0] if cits else (res["citations"][0] if res["citations"] else "[SQL: query:result]")
                        if cit not in evidence_map:
                            evidence_map[cit] = EvidenceItem(
                                citation_id=cit,
                                source_type="sql",
                                title=label,
                                text=json.dumps(row, ensure_ascii=False),
                                score=0.92,
                            )
                except Exception as exc:
                    trace.append({"tool": "run_sql", "reason": label, "error": str(exc)})

        # Collect 2nd-hop entity IDs discovered from SQL results for cross-source lookup
        discovered_ids: list[str] = list(ids)
        for ev in evidence_map.values():
            if ev.source_type == "sql":
                for found in ID_LOOKUP_RE.findall(ev.text):
                    if found not in discovered_ids:
                        discovered_ids.append(found)

        # 2. Logs auto-lookup for exact/discovered IDs or log keywords
        if "logs" in enabled_sources and (
            discovered_ids
            or any(
                w in q_lower
                for w in [
                    "log", "oom", "137", "acl", "s3", "bucket", "storage",
                    "exposure", "breach", "pg_err", "gifting", "ingest", "ip", "audit", "198.51",
                ]
            )
        ):
            if discovered_ids:
                log_q = " ".join(discovered_ids[:4])
            elif any(w in q_lower for w in ["bucket", "s3", "acl", "exposure"]):
                log_q = "s3 public-read PUT_BUCKET_ACL GET_OBJECT"
            else:
                log_q = question
            hits = search_logs(log_q, limit=8)
            trace.append({"tool": "search_logs", "query": log_q, "hits": len(hits)})
            for h in hits:
                cit = h["citation_id"]
                if cit not in evidence_map:
                    evidence_map[cit] = EvidenceItem(
                        citation_id=cit,
                        source_type="log",
                        title=f"{h['file']} line {h['line_number']}",
                        text=h["content"],
                        score=0.88,
                    )

        # 3. Emails / Slack direct ID lookup (using both question IDs and SQL-discovered IDs)
        if "emails" in enabled_sources and (discovered_ids or "email" in q_lower):
            q_em = " ".join(discovered_ids[:4]) if discovered_ids else question
            hits = search_emails(q_em, limit=4)
            trace.append({"tool": "search_emails", "query": q_em, "hits": len(hits)})
            for h in hits:
                cit = h["citation_id"]
                if cit not in evidence_map:
                    evidence_map[cit] = EvidenceItem(
                        citation_id=cit,
                        source_type="email",
                        title=h["subject"],
                        text=f"From: {h['sender']} | Date: {h['timestamp_utc']} | Subject: {h['subject']}\n{h['body']}",
                        score=0.88,
                    )

        if "slack" in enabled_sources and (discovered_ids or "slack" in q_lower):
            q_sl = " ".join(discovered_ids[:4]) if discovered_ids else question
            hits = search_slack(q_sl, limit=6)
            trace.append({"tool": "search_slack", "query": q_sl, "hits": len(hits)})
            for h in hits:
                cit = h["citation_id"]
                if cit not in evidence_map:
                    evidence_map[cit] = EvidenceItem(
                        citation_id=cit,
                        source_type="slack",
                        title=f"{h['channel_name']} ({h['sender_name']})",
                        text=f"{h['timestamp_utc']} {h['sender_name']} ({h['emp_id']}): {h['text']}",
                        score=0.86,
                    )

    def _execute_agent_tool(
        self,
        tool_name: str,
        args: dict[str, Any],
        enabled_sources: set[str],
        evidence_map: dict[str, EvidenceItem],
    ) -> str:
        """Execute a planner-requested tool safely and add results to evidence_map."""
        if tool_name == "search_docs":
            q = str(args.get("query", ""))
            doc_types = self._source_types_for_docs(enabled_sources) or ["pdf", "docx", "md", "txt"]
            chunks = self.retriever.retrieve(q, source_types=doc_types, top_k=6)
            for ch in chunks:
                if ch.citation_id not in evidence_map or ch.final_score > evidence_map[ch.citation_id].score:
                    evidence_map[ch.citation_id] = EvidenceItem(
                        citation_id=ch.citation_id,
                        source_type=ch.source_type,
                        title=f"{ch.source_file} ({ch.section_title})",
                        text=ch.text,
                        score=ch.final_score,
                    )
            return f"Retrieved {len(chunks)} document chunks."

        if tool_name == "run_sql" and "sql" in enabled_sources:
            q = str(args.get("query", ""))
            res = run_readonly_sql(q, max_rows=20)
            for idx, row in enumerate(res["rows"]):
                cit = res["citations"][idx] if idx < len(res["citations"]) else f"[SQL: query:row_{idx+1}]"
                evidence_map[cit] = EvidenceItem(
                    citation_id=cit,
                    source_type="sql",
                    title="SQL Query Result",
                    text=json.dumps(row, ensure_ascii=False),
                    score=0.92,
                )
            return f"SQL returned {res['row_count']} rows."

        if tool_name == "search_logs" and "logs" in enabled_sources:
            q = str(args.get("query", ""))
            lf = args.get("log_file")
            hits = search_logs(q, log_file=lf, limit=10)
            for h in hits:
                evidence_map[h["citation_id"]] = EvidenceItem(
                    citation_id=h["citation_id"],
                    source_type="log",
                    title=f"{h['file']}:{h['line_number']}",
                    text=h["content"],
                    score=0.88,
                )
            return f"Found {len(hits)} matching log lines."

        if tool_name == "search_emails" and "emails" in enabled_sources:
            q = str(args.get("query", ""))
            hits = search_emails(q, limit=5)
            for h in hits:
                evidence_map[h["citation_id"]] = EvidenceItem(
                    citation_id=h["citation_id"],
                    source_type="email",
                    title=h["subject"],
                    text=f"From: {h['sender']} | Date: {h['timestamp_utc']}\n{h['body']}",
                    score=0.88,
                )
            return f"Found {len(hits)} matching emails."

        if tool_name == "search_slack" and "slack" in enabled_sources:
            q = str(args.get("query", ""))
            hits = search_slack(q, limit=8)
            for h in hits:
                evidence_map[h["citation_id"]] = EvidenceItem(
                    citation_id=h["citation_id"],
                    source_type="slack",
                    title=f"{h['channel_name']} ({h['sender_name']})",
                    text=f"{h['timestamp_utc']} {h['sender_name']}: {h['text']}",
                    score=0.86,
                )
            return f"Found {len(hits)} matching Slack messages."

        return f"Tool '{tool_name}' skipped (disabled or unknown)."

    def _clean_line_for_display(self, raw_line: str) -> str:
        """Turn raw markdown/table/log lines into clean readable text without resource clutter."""
        line = raw_line.strip()
        if not line or line.startswith("---"):
            return ""
        # Skip markdown table alignment rows like | :--- | :--- |
        if re.match(r"^\|[\s:\-|]+\|$", line):
            return ""
        # Strip leading markdown heading markers or list bullets
        line = re.sub(r"^#{1,6}\s+", "", line)
        line = re.sub(r"^[-*•]\s+", "", line)
        # Convert markdown table row "| col1 | col2 |" -> "**col1:** col2"
        if line.startswith("|") and line.endswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            cells = [c for c in cells if c]
            if not cells:
                return ""
            # Skip table header rows like "Term | Definition"
            if len(cells) >= 2 and cells[0].lower() in {"term", "term / acronym", "severity", "artifact / table", "field"}:
                return ""
            if len(cells) == 2:
                col0 = cells[0].strip("*")
                line = f"**{col0}:** {cells[1]}"
            else:
                line = " — ".join(cells)
        return line.strip()

    def _format_sql_row(self, json_text: str) -> str:
        """Format a SQL JSON row into a clean human-readable summary."""
        try:
            row = json.loads(json_text)
        except Exception:
            return json_text
        if not isinstance(row, dict) or not row:
            return json_text
        pairs = []
        for k, v in row.items():
            if v is None or v == "":
                continue
            label = k.replace("_", " ").title()
            pairs.append(f"**{label}:** {v}")
        return " | ".join(pairs)

    def _clean_answer_for_display(self, text: str) -> str:
        """Remove bracketed resource citation tags while preserving clean formatting."""
        cleaned = re.sub(r"\s*\[(?:DOC|SQL|LOG|EMAIL|SLACK):\s*[^\]]+\]", "", text)
        cleaned = cleaned.replace("[UNVERIFIED_CITATION_REMOVED]", "")
        # Fix spaces before punctuation left after removing inline citations
        cleaned = re.sub(r"[ \t]+([.,;:!?])", r"\1", cleaned)
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        lines = [ln.rstrip() for ln in cleaned.splitlines()]
        return "\n".join(lines).strip()

    def _extractive_grounded_answer(
        self,
        question: str,
        evidence: list[EvidenceItem],
    ) -> str:
        """Zero-API-key deterministic extractive synthesis formatted cleanly with internal audit citations."""
        q_tokens = {
            t.lower()
            for t in QUERY_TOKEN_RE.findall(question)
            if t.lower() not in {"what", "when", "where", "which", "who", "how", "does", "with", "from", "that", "this", "about", "according"}
        }

        doc_bullets: list[tuple[float, str]] = []
        sql_bullets: list[tuple[float, str]] = []
        activity_bullets: list[tuple[float, str]] = []
        seen_keys: set[str] = set()

        for ev in evidence[:10]:
            if ev.source_type == "sql":
                formatted = self._format_sql_row(ev.text)
                key = formatted.lower()[:90]
                if key not in seen_keys:
                    seen_keys.add(key)
                    sql_bullets.append((ev.score + 0.5, f"- {formatted} {ev.citation_id}"))
                continue

            if ev.source_type in {"log", "email", "slack"}:
                lines_added = 0
                for raw_line in ev.text.splitlines():
                    cleaned = self._clean_line_for_display(raw_line)
                    if len(cleaned) < 20:
                        continue
                    low = cleaned.lower()
                    if any(low.startswith(p) for p in ("from:", "email id:", "subject:", "attachments:", "slack ")):
                        continue
                    overlap = sum(1 for tok in q_tokens if tok in low)
                    key = low[:80]
                    if key not in seen_keys:
                        seen_keys.add(key)
                        activity_bullets.append((ev.score + 0.1 * overlap, f"- {cleaned[:320]} {ev.citation_id}"))
                        lines_added += 1
                        if lines_added >= 2:
                            break
                continue

            for raw_line in ev.text.splitlines():
                line = self._clean_line_for_display(raw_line)
                if len(line) < 20:
                    continue
                lower = line.lower()
                # Skip document metadata boilerplate lines
                if any(lower.startswith(p) for p in ("document id:", "**document id:", "effective date:", "**effective date:", "audience:", "**audience:")):
                    continue
                overlap = sum(1 for tok in q_tokens if tok in lower)
                line_score = ev.score + 0.12 * overlap
                key = lower[:80]
                if key not in seen_keys:
                    seen_keys.add(key)
                    doc_bullets.append((line_score, f"- {line} {ev.citation_id}"))

        doc_bullets.sort(key=lambda x: x[0], reverse=True)
        sql_bullets.sort(key=lambda x: x[0], reverse=True)
        activity_bullets.sort(key=lambda x: x[0], reverse=True)

        sections: list[str] = []
        if sql_bullets:
            sections.append("### Direct Record Match\n" + "\n".join(b for _, b in sql_bullets[:2]))
        if doc_bullets:
            sections.append("### Policy & Documentation\n" + "\n".join(b for _, b in doc_bullets[:3]))
        if activity_bullets:
            sections.append("### Supporting Activity\n" + "\n".join(b for _, b in activity_bullets[:2]))

        if not sections:
            fallback = [f"- {self._clean_line_for_display(ev.text[:320]) or ev.text[:320]} {ev.citation_id}" for ev in evidence[:4]]
            sections.append("### Summary\n" + "\n".join(fallback))

        return "\n\n".join(sections)

    def _select_balanced_evidence(
        self,
        items: list[EvidenceItem],
        max_items: int = 10,
    ) -> list[EvidenceItem]:
        """Select top evidence while preventing high-scoring logs/SQL from crowding out PDFs/docs."""
        ordered = sorted(items, key=lambda e: e.score, reverse=True)
        doc_types = {"pdf", "docx", "md", "txt"}
        buckets: dict[str, list[EvidenceItem]] = {"doc": [], "sql": [], "log": [], "comms": []}
        for ev in ordered:
            if ev.source_type in doc_types:
                buckets["doc"].append(ev)
            elif ev.source_type == "sql":
                buckets["sql"].append(ev)
            elif ev.source_type == "log":
                buckets["log"].append(ev)
            else:
                buckets["comms"].append(ev)

        selected: list[EvidenceItem] = []
        selected_ids: set[str] = set()
        quotas = [("doc", 4), ("sql", 3), ("log", 3), ("comms", 2)]
        for key, cap in quotas:
            for ev in buckets[key][:cap]:
                if ev.citation_id not in selected_ids and len(selected) < max_items:
                    selected.append(ev)
                    selected_ids.add(ev.citation_id)

        for ev in ordered:
            if len(selected) >= max_items:
                break
            if ev.citation_id not in selected_ids:
                selected.append(ev)
                selected_ids.add(ev.citation_id)

        selected.sort(key=lambda e: e.score, reverse=True)
        return selected

    def _format_evidence_block(self, evidence: list[EvidenceItem]) -> str:
        blocks: list[str] = []
        for idx, ev in enumerate(evidence[:10], start=1):
            blocks.append(
                f"--- EVIDENCE #{idx} ---\n"
                f"Citation: {ev.citation_id}\n"
                f"Source: {ev.source_type} | {ev.title}\n"
                f"Content:\n{ev.text[:950]}"
            )
        return "\n\n".join(blocks)

    def answer_question(
        self,
        question: str,
        provider: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        enabled_sources: list[str] | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> AgentResponse:
        """Run the full hallucination-resistant agentic RAG workflow."""
        clean_q = question.strip()
        if not clean_q:
            report = VerificationReport(
                status="abstained",
                grounding_score=1.0,
                citation_count=0,
                notes=["Empty question."],
            )
            return AgentResponse(
                answer=build_abstention_answer("Question was empty."),
                verification=report,
            )

        sources_set = set(enabled_sources or ["documents", "sql", "logs", "emails", "slack"])
        llm_cfg: LLMConfig = resolve_llm_config(provider=provider, api_key=api_key, model=model)
        trace: list[dict[str, Any]] = []
        evidence_map: dict[str, EvidenceItem] = {}

        # Step 1: Multi-clause Hybrid Retrieval over indexed docs/comms
        doc_source_types = self._source_types_for_docs(sources_set)
        sub_queries = self._decompose_query(clean_q)
        if doc_source_types:
            total_hits = 0
            best_sub_score = 0.0
            for sq in sub_queries:
                per_q_k = settings.top_k_context if sq == clean_q else max(4, settings.top_k_context // 2)
                hits = self.retriever.retrieve(
                    sq,
                    source_types=doc_source_types,
                    top_k=per_q_k,
                )
                total_hits += len(hits)
                if hits:
                    best_sub_score = max(best_sub_score, hits[0].final_score)
                for ch in hits:
                    if ch.final_score >= settings.min_retrieval_score:
                        prev = evidence_map.get(ch.citation_id)
                        if prev is None or ch.final_score > prev.score:
                            evidence_map[ch.citation_id] = EvidenceItem(
                                citation_id=ch.citation_id,
                                source_type=ch.source_type,
                                title=f"{ch.source_file} — {ch.section_title}",
                                text=ch.text,
                                score=ch.final_score,
                            )
            trace.append(
                {
                    "tool": "hybrid_retrieve",
                    "sub_queries": sub_queries,
                    "source_types": doc_source_types,
                    "hits": total_hits,
                    "top_score": round(best_sub_score, 4),
                }
            )

        # Step 2: Cross-source deterministic lookups (SQL, Logs, Emails, Slack)
        self._auto_tool_lookup(clean_q, sources_set, evidence_map, trace)

        # Step 2b: Analytical Text-to-SQL for quantitative/aggregation questions
        self._maybe_run_analytical_sql(clean_q, llm_cfg, sources_set, evidence_map, trace)

        # Step 3: Optional Agentic Planning Loop only when initial evidence is sparse/weak
        best_initial_score = max((e.score for e in evidence_map.values()), default=0.0)
        needs_planner = len(evidence_map) < 2 or best_initial_score < 0.55
        if llm_cfg.provider != "extractive" and settings.max_agent_steps > 1 and needs_planner:
            schema_text = get_database_schema()[:1800] if "sql" in sources_set else "(SQL disabled)"
            planner_sys = AGENT_PLANNER_PROMPT.format(
                schema=schema_text,
                enabled_sources=", ".join(sorted(sources_set)),
            )
            for step in range(min(2, settings.max_agent_steps - 1)):
                ev_preview = "\n".join(
                    f"- {ev.citation_id}: {ev.text[:450]}"
                    for ev in list(evidence_map.values())[:8]
                )
                try:
                    raw_plan = call_llm(
                        [
                            {"role": "system", "content": planner_sys},
                            {
                                "role": "user",
                                "content": f"Question: {clean_q}\n\nCurrent Evidence:\n{ev_preview or 'None yet.'}",
                            },
                        ],
                        llm_cfg,
                        temperature=0.0,
                        max_tokens=250,
                    )
                    json_match = re.search(r"\{.*\}", raw_plan, re.S)
                    if not json_match:
                        break
                    plan = json.loads(json_match.group(0))
                    if plan.get("action") != "tool":
                        trace.append({"step": step + 1, "action": "final_ready"})
                        break
                    tool_name = plan.get("tool", "")
                    args = plan.get("args") or {}
                    tool_msg = self._execute_agent_tool(tool_name, args, sources_set, evidence_map)
                    trace.append(
                        {
                            "step": step + 1,
                            "tool": tool_name,
                            "args": args,
                            "reason": plan.get("reason", ""),
                            "result": tool_msg,
                        }
                    )
                except Exception as exc:
                    trace.append({"step": step + 1, "planner_note": f"Skipped step: {exc}"})
                    break

        # Sort and balance evidence across source types so logs/SQL never crowd out docs
        evidence_list = self._select_balanced_evidence(list(evidence_map.values()), max_items=10)

        # Step 4: Pre-Generation Abstention Gate
        top_score = evidence_list[0].score if evidence_list else 0.0
        abstention_reason: str | None = None
        if not evidence_list or top_score < settings.min_retrieval_score:
            abstention_reason = (
                f"No evidence exceeded the minimum relevance threshold ({settings.min_retrieval_score})."
            )
        elif top_score < 0.78:
            # Guard against entity-bait queries (e.g. MWI mentioned alongside out-of-scope years/tickers)
            ev_blob = " ".join(e.text for e in evidence_list).lower()
            years_in_q = re.findall(r"\b(?:19|20)\d{2}\b", clean_q)
            missing_years = [y for y in years_in_q if y not in ev_blob]
            acronyms_in_q = [
                a for a in re.findall(r"\b[A-Z]{4,}\b", clean_q)
                if a not in {"RTMP", "RTMPS", "WEBRTC", "DMCA", "HDFC", "JSON", "SQLITE"}
            ]
            missing_acronyms = [a for a in acronyms_in_q if a.lower() not in ev_blob]
            if missing_years or missing_acronyms:
                missing_items = missing_years + missing_acronyms
                abstention_reason = (
                    f"Key query terms ({', '.join(missing_items)}) do not appear in any retrieved MWI evidence."
                )

        if abstention_reason is not None:
            report = VerificationReport(
                status="abstained",
                grounding_score=1.0,
                citation_count=0,
                notes=[abstention_reason],
            )
            return AgentResponse(
                answer=build_abstention_answer(abstention_reason),
                verification=report,
                evidence=evidence_list,
                trace=trace,
                provider_used=llm_cfg.provider,
                model_used=llm_cfg.model,
            )

        # Step 5: Grounded Answer Generation (with graceful rate-limit fallback)
        used_fallback = False
        if llm_cfg.provider == "extractive":
            draft_answer = self._extractive_grounded_answer(clean_q, evidence_list)
        else:
            evidence_block = self._format_evidence_block(evidence_list)
            conv_messages: list[dict[str, str]] = [
                {"role": "system", "content": SYSTEM_GROUNDING_PROMPT}
            ]
            if history:
                for h_msg in history[-4:]:
                    if h_msg.get("role") in {"user", "assistant"} and h_msg.get("content"):
                        conv_messages.append({"role": h_msg["role"], "content": h_msg["content"]})
            conv_messages.append(
                {
                    "role": "user",
                    "content": (
                        f"QUESTION: {clean_q}\n\n"
                        f"EVIDENCE:\n{evidence_block}\n\n"
                        "Write a clear, concise, strictly grounded answer with exact inline citations."
                    ),
                }
            )
            try:
                draft_answer = call_llm(conv_messages, llm_cfg, temperature=0.0, max_tokens=900)
            except Exception as exc:
                if "429" in str(exc) or "Too Many Requests" in str(exc):
                    used_fallback = True
                    trace.append({"guardrail": "rate_limit_fallback", "error": str(exc)})
                    draft_answer = self._extractive_grounded_answer(clean_q, evidence_list)
                else:
                    raise

        # Step 6: Post-Generation Verification & Self-Correction Repair
        report = verify_answer_grounding(draft_answer, evidence_list, abstained=False)
        final_answer = draft_answer

        if not used_fallback and llm_cfg.provider != "extractive" and (
            report.invalid_citations or report.ungrounded_entities or report.citation_count == 0
        ):
            repair_prompt = (
                "Your previous draft failed the grounding audit:\n"
                f"- Invalid citations: {report.invalid_citations}\n"
                f"- Ungrounded entity IDs: {report.ungrounded_entities}\n"
                f"- Valid citation count: {report.citation_count}\n\n"
                "Rewrite the answer using ONLY facts and exact citation tags from EVIDENCE. "
                "Remove any unsupported claims or invalid citations.\n\n"
                f"DRAFT:\n{draft_answer}\n\n"
                f"EVIDENCE:\n{self._format_evidence_block(evidence_list)}"
            )
            try:
                repaired = call_llm(
                    [
                        {"role": "system", "content": SYSTEM_GROUNDING_PROMPT},
                        {"role": "user", "content": repair_prompt},
                    ],
                    llm_cfg,
                    temperature=0.0,
                    max_tokens=1100,
                )
                repaired_report = verify_answer_grounding(repaired, evidence_list, abstained=False)
                trace.append(
                    {
                        "guardrail": "self_correction_repair",
                        "before_score": round(report.grounding_score, 3),
                        "after_score": round(repaired_report.grounding_score, 3),
                    }
                )
                if repaired_report.grounding_score >= report.grounding_score:
                    final_answer = repaired
                    report = repaired_report
            except Exception as exc:
                trace.append({"guardrail": "repair_failed", "error": str(exc)})

        if report.invalid_citations:
            final_answer = strip_invalid_citations(final_answer, report.invalid_citations)
            report = verify_answer_grounding(final_answer, evidence_list, abstained=False)

        display_answer = self._clean_answer_for_display(final_answer)

        return AgentResponse(
            answer=display_answer,
            verification=report,
            evidence=evidence_list,
            trace=trace,
            provider_used="extractive (rate-limit fallback)" if used_fallback else llm_cfg.provider,
            model_used="deterministic-grounded-v1" if used_fallback else llm_cfg.model,
        )
