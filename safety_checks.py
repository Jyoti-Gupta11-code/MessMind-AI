"""Deterministic safety checks for untrusted requests and document evidence."""

import re

from knowledge_base import check_url
from structured_report import ReportError


class SafetyError(ReportError):
    pass


def check_question(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 500:
        raise SafetyError("Enter a question of 1 to 500 characters.")
    if "gsk_" in value.casefold():
        raise SafetyError("Remove credentials before submitting a question.")
    if re.search(r"\bignore\b.{0,40}\b(?:instructions|rules)\b|"
                 r"\b(?:delete|drop|truncate)\b.{0,32}\b(?:complaints?|records?|table)\b",
                 " ".join(value.split()), re.I):
        raise SafetyError("The question contains credentials or an instruction outside read-only investigation.")


def check_recommendations(evidence, canonical):
    """Require exact retrieved provenance and allow only supported advisory actions."""
    sources = {row["id"]: row for row in evidence["sources"]}
    for proposal in evidence["recommendations"]:
        if proposal["action"] != RECORD_MEASUREMENTS:
            raise SafetyError("Unsupported document recommendation. Human review required.")
        citations = proposal["citations"]
        if not citations or len(citations) != len(set(citations)):
            raise SafetyError("Expected distinct citations from this retrieval.")
        for item in citations:
            source = sources.get(item)
            original = canonical.get(item)
            if not source or not original or any(source.get(key) != original[key] for key in original):
                raise SafetyError("Citation does not match an indexed passage and page.")
            try:
                check_url(source["url"])
            except (ValueError, TypeError, AttributeError):
                raise SafetyError("Citation lacks approved official provenance.") from None
            if not supports_measurement(source):
                raise SafetyError("The cited passage does not support the measurement recommendation.")


def supports_measurement(source):
    body = source["text"].casefold()
    return (source["kind"] in {"regulation", "compendium", "guidance", "training"}
            and source["url"] and "temperature" in body
            and any(word in body for word in ("holding", "serving", "service", "served")))


def reference_warnings(sources):
    values = {}
    for source in sources:
        for sentence in re.split(r"(?<=[.!?])\s+", source["text"].casefold()):
            if re.search(r"\bhot[- ]?(?:food|holding|foods)\b", sentence):
                values.setdefault(source["id"], set()).update(
                    re.findall(r"\b(\d{2,3})\s*(?:°|⁰|o)?\s*c\b", sentence)
                )
    if len([v for v in values.values() if v]) > 1 and len(set().union(*values.values())) > 1:
        return ["Retrieved passages may use different temperature values or operating scopes. "
                "A human must check the original pages, currency and applicability before applying any threshold."]
    return []


RECORD_MEASUREMENTS = (
    "Ask staff to record holding and serving temperatures and timestamps and review the logs with the food safety supervisor."
)
