"""Provider-independent complaint report generation and validation."""

import json
from typing import Protocol

from report_prompts import DEFAULT_STRATEGY, TOOL_REPORT_POLICY, prompt_instructions
from structured_report import (
    DraftReport, EVIDENCE_SOURCE, REPORT_SCHEMA, ReportError, review_priority, validate_report,
)


KNOWN_REPORT_CATEGORIES = frozenset(("cold_food", "repeated_menu", "oily_food"))


class TextProvider(Protocol):
    def generate(self, *, instructions: str, evidence: str, schema: dict) -> str:
        """Return the provider's structured response as JSON text."""


class MockTextProvider:
    """Produce an offline fixture from the same evidence a live provider would receive."""

    def generate(self, *, instructions, evidence, schema):
        facts = json.loads(evidence)
        suggestions = {
            "cold_food": "Check holding temperatures and serving delays before service.",
            "repeated_menu": "Compare planned and served menus and rotate dishes where feasible.",
            "oily_food": "Review oil portions with kitchen staff and standardize the recipe.",
        }
        categories = [
            {
                **row,
                "priority": review_priority(row["flagged"]),
                "supporting_evidence": {"source": EVIDENCE_SOURCE, "report_count": row["count"]},
                "possible_causes": (
                    ["Could food be cooling while waiting for service?"]
                    if row["category"] == "cold_food" else []
                ),
                "recommended_action": suggestions.get(
                    row["category"], "Ask mess staff to review the reported issue.",
                ),
                "review_status": facts["review_statuses"][row["category"]],
            }
            for row in facts["categories"]
        ]
        ranked = sorted(categories, key=lambda row: -row["count"])
        return json.dumps({
            "total": facts["total"],
            "categories": categories,
            "summary": (
                "Some complaint categories reached the review threshold."
                if any(row["flagged"] for row in ranked)
                else "The selected feedback contains reports below the review threshold."
            ),
            "recommendations": list(dict.fromkeys(
                row["recommended_action"]
                for row in ranked[:3]
            )),
        })


def generate_report(provider: TextProvider, results, *, threshold, start, end,
                    strategy=DEFAULT_STRATEGY, tool_observation=None):
    instructions = prompt_instructions(strategy)
    results = tuple(results)
    categories = [
        {"category": category, "count": count, "flagged": flagged}
        for category, count, flagged, _ in results
    ]
    if not categories:
        return DraftReport("No complaints are available for the selected dates.", ())
    facts = {
        "total": sum(row["count"] for row in categories),
        "categories": categories,
        "threshold": threshold,
        "utc_start": start,
        "utc_end": end,
    }
    if len(json.dumps(facts)) > 8_000:
        raise ReportError("Evidence exceeds the report size limit. Select a narrower date range.")
    local_categories = {}
    review_statuses = {}
    for index, (row, original) in enumerate(zip(categories, results), start=1):
        name, _, flagged, status = original
        label = name if name in KNOWN_REPORT_CATEGORIES else f"custom_category_{index}"
        local_categories[label] = name
        row["category"] = label
        review_statuses[label] = status or ("pending" if flagged else "none")
    facts["review_statuses"] = review_statuses
    if tool_observation is not None:
        instructions += "\n\n" + TOOL_REPORT_POLICY
        facts["tool_observation"] = tool_observation
    evidence = json.dumps(facts)
    if len(evidence) > 8_000:
        raise ReportError("Evidence exceeds the report size limit. Select a narrower date range.")
    raw = provider.generate(instructions=instructions, evidence=evidence, schema=REPORT_SCHEMA)
    return validate_report(raw, facts, local_categories)
