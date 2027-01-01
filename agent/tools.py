"""LangChain tools for the Bug Triage Agent."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from langchain_core.tools import tool

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
KNOWN_ISSUES_PATH = DATA_DIR / "known_issues.jsonl"
SERVICE_CATALOG_PATH = DATA_DIR / "service_catalog.json"

REQUIRED_TICKET_KEYS: tuple[str, ...] = (
    "severity",
    "component",
    "summary",
    "repro_steps",
    "suggested_fix",
    "owner_team",
    "duplicate_id",
)
VALID_SEVERITIES: tuple[str, ...] = ("critical", "high", "medium", "low")
FALLBACK_OWNER_TEAM = "platform-triage"
FALLBACK_OWNER_INFO: dict[str, Any] = {
    "owner_team": FALLBACK_OWNER_TEAM,
    "slack_channel": "#platform-triage",
    "sla_hours": 24,
    "escalation_contact": "@triage-oncall",
}

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "api",
        "app",
        "are",
        "as",
        "at",
        "be",
        "bug",
        "by",
        "can",
        "cannot",
        "does",
        "error",
        "failing",
        "fails",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "issue",
        "it",
        "its",
        "new",
        "no",
        "not",
        "of",
        "on",
        "or",
        "page",
        "request",
        "response",
        "returns",
        "service",
        "that",
        "the",
        "this",
        "to",
        "user",
        "users",
        "when",
        "with",
        "after",
        "all",
        "broken",
    }
)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_+][a-z0-9]+)*")


def _tokenize(text: str) -> set[str]:
    """Lowercase and extract meaningful tokens excluding common stopwords."""
    tokens = set(_TOKEN_RE.findall(text.lower()))
    return {t for t in tokens if t not in _STOPWORDS and len(t) > 1}


def _load_known_issues(path: Path = KNOWN_ISSUES_PATH) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            issues.append(json.loads(stripped))
    return issues


def _load_service_catalog(path: Path = SERVICE_CATALOG_PATH) -> dict[str, dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _score_issue(query_lower: str, query_tokens: set[str], issue: dict[str, Any]) -> tuple[float, int]:
    """Return (score, distinct_hit_count) for a known issue against a query."""
    score = 0.0
    hits: set[str] = set()

    for kw in issue.get("keywords", []):
        kw_lower = kw.strip().lower()
        if not kw_lower:
            continue
        if " " in kw_lower:
            if kw_lower in query_lower:
                score += 3.0
                hits.add(kw_lower)
                continue
            # Partial token overlap for multi-word phrases
            kw_tokens = _tokenize(kw_lower)
            overlap = query_tokens & kw_tokens
            if overlap:
                score += 1.5 * len(overlap)
                hits.update(overlap)
        else:
            if kw_lower in query_tokens or (
                len(kw_lower) >= 3 and re.search(rf"\b{re.escape(kw_lower)}\b", query_lower)
            ):
                if kw_lower not in hits:
                    score += 1.5
                    hits.add(kw_lower)

    title_tokens = _tokenize(issue.get("title", ""))
    for tok in query_tokens & title_tokens:
        if tok not in hits:
            score += 1.0
            hits.add(tok)

    return score, len(hits)


@tool
def search_known_issues(query: str) -> str:
    """Search the local known-issues base for possible duplicate bugs.

    Args:
        query: Short keywords or symptom summary describing the bug report.

    Returns:
        Formatted matching issues with ID, title, component, status, and root cause,
        or "NO_MATCH" when no known issue meets the overlap threshold.
    """
    query_lower = query.strip().lower()
    if not query_lower:
        return "NO_MATCH"

    query_tokens = _tokenize(query_lower)
    issues = _load_known_issues()

    scored: list[tuple[float, dict[str, Any]]] = []
    for issue in issues:
        score, hit_count = _score_issue(query_lower, query_tokens, issue)
        # Require either a strong score (>= 3.0) with at least 2 matching terms,
        # or an exact multi-word phrase hit (score >= 3.0 and hit_count >= 1 with space in hit).
        has_phrase_hit = any(
            " " in kw.strip() and kw.strip().lower() in query_lower
            for kw in issue.get("keywords", [])
        )
        if (score >= 3.0 and hit_count >= 2) or (has_phrase_hit and score >= 3.0):
            scored.append((score, issue))

    if not scored:
        return "NO_MATCH"

    scored.sort(key=lambda pair: (-pair[0], pair[1]["issue_id"]))
    lines: list[str] = []
    for score, issue in scored[:3]:
        lines.append(
            f"- {issue['issue_id']} | {issue['title']} | "
            f"component={issue['component']} | status={issue['status']} | "
            f"score={score:.1f} | root_cause={issue['root_cause']}"
        )
    return "\n".join(lines)


@tool
def lookup_service_owner(component: str) -> str:
    """Look up the owning team, Slack channel, and SLA for a service component.

    Args:
        component: Component identifier (for example: auth, billing, checkout).

    Returns:
        JSON string containing owner_team, slack_channel, sla_hours, and
        escalation_contact. Returns "UNKNOWN_COMPONENT" with fallback
        owner_team "platform-triage" if the component is not in the catalog.
    """
    key = component.strip().lower()
    catalog = _load_service_catalog()

    if key in catalog:
        entry = catalog[key]
        return json.dumps(
            {
                "component": key,
                "owner_team": entry["owner_team"],
                "slack_channel": entry["slack_channel"],
                "sla_hours": entry["sla_hours"],
                "escalation_contact": entry["escalation_contact"],
            }
        )

    fallback = {"component": key, **FALLBACK_OWNER_INFO}
    return f"UNKNOWN_COMPONENT: {json.dumps(fallback)}"


def validate_ticket_dict(ticket: Any) -> tuple[bool, list[str]]:
    """Validate a parsed ticket dictionary against the strict triage schema."""
    errors: list[str] = []
    if not isinstance(ticket, dict):
        return False, ["ticket must be a JSON object"]

    expected = set(REQUIRED_TICKET_KEYS)
    actual = set(ticket.keys())
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing:
        errors.append(f"missing keys: {', '.join(missing)}")
    if extra:
        errors.append(f"unexpected keys: {', '.join(extra)}")

    if "severity" in ticket:
        sev = ticket["severity"]
        if not isinstance(sev, str) or sev not in VALID_SEVERITIES:
            errors.append(
                f"severity must be one of {list(VALID_SEVERITIES)} (lowercase)"
            )

    for str_key in ("component", "summary", "suggested_fix", "owner_team"):
        if str_key in ticket:
            val = ticket[str_key]
            if not isinstance(val, str) or not val.strip():
                errors.append(f"{str_key} must be a non-empty string")

    if "repro_steps" in ticket:
        steps = ticket["repro_steps"]
        if (
            not isinstance(steps, list)
            or len(steps) == 0
            or not all(isinstance(item, str) and item.strip() for item in steps)
        ):
            errors.append("repro_steps must be a non-empty list of non-empty strings")

    if "duplicate_id" in ticket:
        dup = ticket["duplicate_id"]
        if dup is not None and (not isinstance(dup, str) or not dup.strip()):
            errors.append("duplicate_id must be null or a non-empty string")

    return (len(errors) == 0), errors


@tool
def validate_ticket_schema(ticket_json: str) -> str:
    """Validate a candidate triage ticket JSON string against the required schema.

    Required exact keys:
    severity, component, summary, repro_steps, suggested_fix, owner_team, duplicate_id.

    Args:
        ticket_json: Candidate JSON object serialized as a string (no markdown fences).

    Returns:
        "VALID" if all checks pass, otherwise "INVALID: <details>".
    """
    try:
        parsed = json.loads(ticket_json)
    except json.JSONDecodeError as exc:
        return f"INVALID: JSON parse error: {exc.msg}"

    ok, errors = validate_ticket_dict(parsed)
    if ok:
        return "VALID"
    return "INVALID: " + "; ".join(errors)


ALL_TOOLS = [search_known_issues, lookup_service_owner, validate_ticket_schema]
TOOLS_BY_NAME = {t.name: t for t in ALL_TOOLS}
