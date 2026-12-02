"""Multi-layer hallucination resistance: abstention gates, citation audit, entity verification."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Matches [DOC: ...], [SQL: ...], [LOG: ...], [EMAIL: ...], [SLACK: ...]
CITATION_RE = re.compile(r"\[(?:DOC|SQL|LOG|EMAIL|SLACK):\s*[^\]]+\]")
ENTITY_ID_RE = re.compile(
    r"\b(?:EMP|CR|AG|PRJ|TXN|PAY|INC|EM|SL|PERM|STR|OV|VWR)-\d+(?:-\d+)?\b",
    re.I,
)
# Numbers with units, currency, percentages, or >=2 digits (avoids false-positives on bullet numbering 1., 2.)
SIGNIFICANT_NUM_RE = re.compile(
    r"(?:₹\s*[\d,]+(?:\.\d+)?|\b\d[\d,]*(?:\.\d+)?\s*(?:%|ms|sec|min|hours?|hrs?|days?|years?|kbps|mb|gb)\b|\b\d{2,}(?:,\d{3})*(?:\.\d+)?\b)",
    re.I,
)


@dataclass
class EvidenceItem:
    """Normalized piece of retrieved or tool-fetched evidence."""

    citation_id: str
    source_type: str
    title: str
    text: str
    score: float = 1.0

    def to_dict(self) -> dict:
        return {
            "citation_id": self.citation_id,
            "source_type": self.source_type,
            "title": self.title,
            "text": self.text,
            "score": round(self.score, 4),
        }


@dataclass
class VerificationReport:
    """Audit report describing how well the answer is grounded in retrieved evidence."""

    status: str  # "verified" | "partially_grounded" | "abstained"
    grounding_score: float
    citation_count: int
    valid_citations: list[str] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)
    ungrounded_entities: list[str] = field(default_factory=list)
    ungrounded_numbers: list[str] = field(default_factory=list)
    sentence_citation_ratio: float = 0.0
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "grounding_score": round(self.grounding_score, 3),
            "citation_count": self.citation_count,
            "valid_citations": self.valid_citations,
            "invalid_citations": self.invalid_citations,
            "ungrounded_entities": self.ungrounded_entities,
            "ungrounded_numbers": self.ungrounded_numbers,
            "sentence_citation_ratio": round(self.sentence_citation_ratio, 3),
            "notes": self.notes,
        }


def normalize_citation(cit: str) -> str:
    """Normalize internal whitespace in a citation tag."""
    return re.sub(r"\s+", " ", cit.strip())


def build_abstention_answer(reason: str) -> str:
    """Standard deterministic abstention message when evidence is insufficient."""
    return (
        "Insufficient verified evidence in the MWI dataset to answer this question.\n\n"
        f"**Reason:** {reason}\n\n"
        "Try rephrasing with specific document names, employee/creator IDs (e.g., `EMP-015`, `CR-173`), "
        "or enable additional data sources (Documents, SQLite DB, Logs, Emails, Slack)."
    )


def verify_answer_grounding(
    answer: str,
    evidence: list[EvidenceItem],
    abstained: bool = False,
) -> VerificationReport:
    """Audit citations, entity IDs, numeric claims, and sentence coverage against evidence."""
    if abstained:
        return VerificationReport(
            status="abstained",
            grounding_score=1.0,
            citation_count=0,
            notes=["Abstained cleanly due to insufficient supporting evidence."],
        )

    valid_citation_set = {normalize_citation(e.citation_id) for e in evidence}
    # Also allow [DOC: filename] prefix matches if page wasn't repeated or vice-versa
    valid_files = {
        e.citation_id.split("#")[0].strip() + "]" if "#" in e.citation_id else e.citation_id
        for e in evidence
    }
    evidence_corpus = "\n".join(f"{e.citation_id} {e.title} {e.text}" for e in evidence)
    evidence_corpus_lower = evidence_corpus.lower()
    # Normalized digits-only version for comma-insensitive numeric lookup (e.g. 25,000 vs 25000)
    evidence_num_norm = evidence_corpus_lower.replace(",", "")

    found_cits = [normalize_citation(c) for c in CITATION_RE.findall(answer)]
    valid_cits: list[str] = []
    invalid_cits: list[str] = []
    for c in found_cits:
        if c in valid_citation_set or c in valid_files:
            if c not in valid_cits:
                valid_cits.append(c)
        else:
            if c not in invalid_cits:
                invalid_cits.append(c)

    # Check entity IDs mentioned in the answer (excluding IDs inside citation brackets)
    answer_no_cits = CITATION_RE.sub("", answer)
    answer_entities = sorted({m.upper() for m in ENTITY_ID_RE.findall(answer_no_cits)})
    ungrounded_entities = [
        eid for eid in answer_entities if eid.lower() not in evidence_corpus_lower
    ]

    # Check significant numbers in the answer
    raw_nums = SIGNIFICANT_NUM_RE.findall(answer_no_cits)
    ungrounded_numbers: list[str] = []
    for num_str in raw_nums:
        # Extract pure numeric core
        core = re.sub(r"[^0-9.]", "", num_str.replace(",", ""))
        if not core:
            continue
        if core not in evidence_num_norm:
            # Handle float formatting variations like 2000 vs 2000.00
            try:
                fval = float(core)
                alt = str(int(fval)) if fval.is_integer() else str(fval)
                if alt not in evidence_num_norm and num_str not in ungrounded_numbers:
                    ungrounded_numbers.append(num_str.strip())
            except ValueError:
                if num_str not in ungrounded_numbers:
                    ungrounded_numbers.append(num_str.strip())

    # Sentence/bullet citation coverage
    lines = [
        ln.strip()
        for ln in answer.splitlines()
        if ln.strip() and not ln.strip().startswith("#") and len(ln.strip()) > 20
    ]
    cited_lines = sum(1 for ln in lines if CITATION_RE.search(ln))
    sent_ratio = (cited_lines / len(lines)) if lines else (1.0 if valid_cits else 0.0)

    notes: list[str] = []
    score = 1.0
    if not valid_cits:
        score -= 0.45
        notes.append("No verified source citations found in the response.")
    if invalid_cits:
        score -= min(0.35, 0.15 * len(invalid_cits))
        notes.append(f"Detected unverified citation tags: {', '.join(invalid_cits)}")
    if ungrounded_entities:
        score -= min(0.35, 0.15 * len(ungrounded_entities))
        notes.append(f"Entity IDs not seen in retrieved evidence: {', '.join(ungrounded_entities)}")
    if ungrounded_numbers:
        score -= min(0.25, 0.08 * len(ungrounded_numbers))
        notes.append(f"Numeric values not directly matched in evidence: {', '.join(ungrounded_numbers)}")
    if lines and sent_ratio < 0.5:
        score -= 0.15
        notes.append("Fewer than half of answer lines include inline citations.")

    score = max(0.0, min(1.0, score))
    if score >= 0.8 and not invalid_cits and not ungrounded_entities:
        status = "verified"
    elif score >= 0.45:
        status = "partially_grounded"
    else:
        status = "unverified"

    if not notes:
        notes.append("All citations, identifiers, and figures match retrieved MWI evidence.")

    return VerificationReport(
        status=status,
        grounding_score=score,
        citation_count=len(valid_cits),
        valid_citations=valid_cits,
        invalid_citations=invalid_cits,
        ungrounded_entities=ungrounded_entities,
        ungrounded_numbers=ungrounded_numbers,
        sentence_citation_ratio=sent_ratio,
        notes=notes,
    )


def strip_invalid_citations(answer: str, invalid_citations: list[str]) -> str:
    """Remove fabricated citation tags if any remain after repair."""
    cleaned = answer
    for bad in invalid_citations:
        cleaned = cleaned.replace(bad, "[UNVERIFIED_CITATION_REMOVED]")
    return cleaned
