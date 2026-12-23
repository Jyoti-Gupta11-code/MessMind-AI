"""Report contract, strict JSON parsing, and local evidence validation."""

from dataclasses import dataclass
import json
import re

from report_prompts import EVIDENCE_LIMIT


SCHEMA_VERSION = "2.0.0"
REVIEW_STATUSES = ("pending", "in_review", "resolved")
EVIDENCE_SOURCE = "sqlite_complaint_count"


def object_schema(**properties):
    return {"type": "object", "properties": properties,
            "required": list(properties), "additionalProperties": False}


def enum_schema(*values):
    return {"type": "string", "enum": list(values)}


TEXT = {"type": "string"}
INTEGER = {"type": "integer"}
STATS_ROW = object_schema(
    category=TEXT,
    count=INTEGER,
    flagged={"type": "boolean"},
    priority=enum_schema("review_required", "routine"),
    supporting_evidence=object_schema(source=enum_schema(EVIDENCE_SOURCE), report_count=INTEGER),
    possible_causes={"type": "array", "items": TEXT},
    recommended_action=TEXT,
    review_status=enum_schema(*REVIEW_STATUSES, "none"),
)
REPORT_SCHEMA = object_schema(
    total=INTEGER,
    categories={"type": "array", "items": STATS_ROW},
    summary=TEXT,
    recommendations={"type": "array", "items": TEXT},
)


class ReportError(ValueError):
    """A safe-to-display report failure."""


@dataclass(frozen=True)
class SupportingEvidence:
    source: str
    report_count: int


@dataclass(frozen=True)
class ComplaintAnalysis:
    category: str
    count: int
    flagged: bool
    priority: str
    supporting_evidence: SupportingEvidence
    review_status: str
    possible_causes: tuple[str, ...]
    recommended_action: str


@dataclass(frozen=True)
class DraftReport:
    summary: str
    recommendations: tuple[str, ...]
    evidence_limit: str = EVIDENCE_LIMIT
    total: int = 0
    categories: tuple[ComplaintAnalysis, ...] = ()


def reject_json_constant(_value):
    raise ValueError("Nonstandard JSON constant.")


def unique_json_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON property.")
    return result


def parse_response(raw):
    if not isinstance(raw, str) or len(raw) > 128_000:
        raise ReportError("Model response was not valid JSON or exceeded the response limit.")
    try:
        return json.loads(raw, parse_constant=reject_json_constant, object_pairs_hook=unique_json_object)
    except (ValueError, RecursionError):
        raise ReportError("Model response was not valid JSON.") from None


def validate_shape(value, schema, path="report"):
    """Enforce the same small JSON Schema subset sent to Groq, without coercion."""
    kind = schema["type"]
    expected_type = {"object": dict, "array": list, "string": str, "integer": int, "boolean": bool}[kind]
    if type(value) is not expected_type:
        raise ReportError(f"Invalid output type at {path}. Expected {kind}.")
    if "enum" in schema and value not in schema["enum"]:
        raise ReportError(f"Invalid allowed value at {path}.")
    if kind == "object":
        if value.keys() != schema["properties"].keys():
            raise ReportError(f"Missing or unexpected fields at {path}.")
        for field, rule in schema["properties"].items():
            validate_shape(value[field], rule, f"{path}.{field}")
    elif kind == "array":
        for index, item in enumerate(value):
            validate_shape(item, schema["items"], f"{path}[{index}]")


def valid_prose(value, max_length):
    claims_authority = re.search(r"\b(?:fssai|regulations?|the law)\b.{0,70}\b(?:requires?|mandates?|prohibits?)\b"
                                 r"|\b(?:legally required|violates? (?:the )?(?:law|regulations?))\b",
                                 value, re.I)
    return not claims_authority and 0 < len(value.strip()) <= max_length and all(
        character.isprintable() and not character.isnumeric() for character in value
    )


def review_priority(flagged):
    return "review_required" if flagged else "routine"


def validate_report(raw, facts, local_categories):
    report = parse_response(raw)
    validate_shape(report, REPORT_SCHEMA)
    expected = {row["category"]: row for row in facts["categories"]}
    rows = {row["category"]: row for row in report["categories"]}
    if len(rows) != len(report["categories"]) or rows.keys() != expected.keys():
        raise ReportError("Model categories do not match the SQLite snapshot.")
    if report["total"] != facts["total"]:
        raise ReportError("Model statistics do not match the SQLite snapshot.")

    verified_rows = []
    for category, snapshot in expected.items():
        row = rows[category]
        count = snapshot["count"]
        if row["count"] != count or row["supporting_evidence"]["report_count"] != count:
            raise ReportError("Model statistics do not match the SQLite snapshot.")
        flagged = count >= facts["threshold"]
        status = facts["review_statuses"][category]
        if (row["flagged"] != flagged or row["priority"] != review_priority(flagged)
                or row["review_status"] != status):
            raise ReportError("Model flag, priority or review status violates the report rules.")
        causes = row["possible_causes"]
        action = row["recommended_action"]
        if len(causes) > 3 or not all(
            valid_prose(cause, 300) and cause.rstrip().endswith("?") for cause in causes
        ):
            raise ReportError("Possible causes must be brief investigation questions without numeric characters.")
        if not valid_prose(action, 300):
            raise ReportError("Invalid draft causes or action. Use brief text without numeric characters.")
        verified_rows.append(ComplaintAnalysis(
            category=local_categories[category], count=count, flagged=flagged,
            priority=review_priority(flagged), review_status=status,
            supporting_evidence=SupportingEvidence(EVIDENCE_SOURCE, count),
            possible_causes=tuple(cause.strip() for cause in causes), recommended_action=action.strip(),
        ))

    recommendations = report["recommendations"]
    if (not valid_prose(report["summary"], 600) or not 1 <= len(recommendations) <= 3
            or not all(valid_prose(item, 300) for item in recommendations)):
        raise ReportError(
            "Model narrative must contain a brief summary and one to three suggestions without numeric characters."
        )
    return DraftReport(
        report["summary"].strip(), tuple(item.strip() for item in recommendations),
        total=facts["total"], categories=tuple(verified_rows),
    )
