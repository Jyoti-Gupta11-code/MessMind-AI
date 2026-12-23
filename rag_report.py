"""Join a local document observation to the existing verified investigation."""

from dataclasses import asdict
from datetime import timedelta
import hashlib
import json
import re

from autonomy_store import audit, control, stamp, utc_clock
from complaint_tools import ToolCall, dispatch
from investigation import open_read_only
from knowledge_base import KnowledgeBase
from llm_report import MockTextProvider, generate_report
from safety_checks import RECORD_MEASUREMENTS, check_question, check_recommendations, reference_warnings, supports_measurement


LIMIT = "Complaint reports cannot confirm a cause. Actual holding temperatures and serving-delay records were not verified."


def wants_references(question):
    return bool(re.search(r"\b(fssai|guidelines?|regulations?|schedule 4|hygiene|food safety|evidence|documents?)\b",
                          question, flags=re.I))


def references(question, *, top_k=4, minimum=0.12, kind="official", base=None):
    check_question(question)
    base = base or KnowledgeBase()
    query = ("cold food hot holding temperature service reheating catering"
             if "cold food" in question.casefold() else question)
    sources = base.search(query, top_k=top_k, minimum=minimum, kind=kind)
    topical = [item for item in sources if supports_measurement(item)]
    proposals = []
    if "cold food" in question.casefold() and topical:
        proposals.append({
            "action": RECORD_MEASUREMENTS,
            "citations": [item["id"] for item in topical[:2]],
        })
    evidence = {
        "mode": "offline deterministic retrieval and evidence composition",
        "sources": sources, "recommendations": proposals, "evidence_limit": LIMIT,
        "notice": ("References provide context. Verify applicability before operational use." if sources
                   else "No matching reference met the retrieval threshold. No document-based advice was generated."),
        "warnings": reference_warnings(sources),
    }
    if proposals:
        check_recommendations(evidence, base.citation_records(item["id"] for item in sources))
    return evidence


def cold_food_investigation(path, question, *, top_k=4, minimum=0.12, kind="official", base=None, now=None):
    check_question(question)
    cutoff = (now or utc_clock()).date() + timedelta(days=1)
    args = '{"category":"cold_food","lookback_days":30}'
    with open_read_only(path) as connection:
        connection.execute("BEGIN")
        statistics = dispatch(connection, ToolCall("get_complaint_statistics", args), as_of=cutoff, threshold=2)
        history = dispatch(connection, ToolCall("get_historical_feedback", args), as_of=cutoff, threshold=2)
        prior_reports = []
        if connection.execute("SELECT 1 FROM sqlite_master WHERE name='autonomy_reports'").fetchone():
            prior_reports = [{"id": row[0], "created_at": row[1], "mode": row[2]} for row in connection.execute("""
                SELECT r.id,r.created_at,r.mode FROM autonomy_reports r
                JOIN autonomy_tasks t ON t.id=r.task_id
                WHERE t.category IN ('cold_food','all') ORDER BY r.id DESC LIMIT 3
            """)]
    contextual = references(question, top_k=top_k, minimum=minimum, kind=kind, base=base)
    draft = generate_report(MockTextProvider(), statistics.rows, threshold=2, start=statistics.start,
                            end=statistics.end, tool_observation={
                                "tool": "get_historical_feedback", **history.details,
                            }) if statistics.rows else None
    return {
        "mode": "mock", "statistics": asdict(statistics), "history": asdict(history),
        "complaint_scope": "All meals are included. The complaint register does not record a verified meal period, so dinner-only counts cannot be confirmed.",
        "draft": asdict(draft) if draft else None, "reference_evidence": contextual,
        "previous_reports": prior_reports,
    }


def save_cold_food_report(path, report):
    if not report["draft"] or not report["reference_evidence"]["recommendations"]:
        raise ValueError("A saved RAG report requires both complaint data and a supported reference.")
    now = utc_clock()
    body = {
        **report,
        "draft": {**report["draft"], "recommendations": [
            item["action"] for item in report["reference_evidence"]["recommendations"]
        ]},
    }
    encoded = json.dumps(body, sort_keys=True)
    evidence_key = json.dumps({key: value for key, value in body.items() if key != "previous_reports"},
                              sort_keys=True)
    key = "rag:" + hashlib.sha256(evidence_key.encode()).hexdigest()
    with control(path, write=True) as connection:
        saved = connection.execute("""
            SELECT r.id FROM autonomy_reports r JOIN autonomy_tasks t ON r.task_id=t.id WHERE t.task_key=?
        """, (key,)).fetchone()
        if saved:
            return saved[0]
        cursor = connection.execute("""
            INSERT INTO autonomy_tasks(task_key,kind,category,cutoff,status,ready_at,created_at)
            VALUES (?,'manual','cold_food',?,'completed',?,?)
        """, (key, report["statistics"]["end"], stamp(now), stamp(now)))
        added = connection.execute("""
            INSERT INTO autonomy_reports(task_id,created_at,mode,report_json) VALUES (?,?,'mock',?)
        """, (cursor.lastrowid, stamp(now), encoded))
        audit(connection, now, "rag_report_saved", task_id=cursor.lastrowid)
        return added.lastrowid


def task_references(task):
    category = task["category"].replace("_", " ")
    return references("food safety hygiene catering" if category == "all" else category)
