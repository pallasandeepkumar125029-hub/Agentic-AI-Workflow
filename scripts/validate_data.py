"""Validate JSON/JSONL data files for syntax, counts, unique IDs, and enums."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

SERVICE_CATALOG_PATH = DATA_DIR / "service_catalog.json"
KNOWN_ISSUES_PATH = DATA_DIR / "known_issues.jsonl"
EVAL_CASES_PATH = DATA_DIR / "eval_cases.jsonl"

VALID_SEVERITIES = {"critical", "high", "medium", "low"}
VALID_DIFFICULTIES = {
    "easy",
    "duplicate-match",
    "ambiguous-severity",
    "multi-component",
    "unknown-component",
}
VALID_ISSUE_STATUSES = {
    "open",
    "triaged",
    "investigating",
    "fix_in_progress",
    "monitoring",
    "resolved",
}
VALID_TOOLS = {
    "search_known_issues",
    "lookup_service_owner",
    "validate_ticket_schema",
}
FALLBACK_OWNER_TEAM = "platform-triage"

REQUIRED_CATALOG_FIELDS = {
    "owner_team",
    "slack_channel",
    "sla_hours",
    "escalation_contact",
}
REQUIRED_ISSUE_FIELDS = {
    "issue_id",
    "title",
    "keywords",
    "component",
    "root_cause",
    "status",
}
REQUIRED_EVAL_FIELDS = {
    "id",
    "difficulty",
    "bug_report",
    "expected_tools",
    "expected_severity",
    "expected_owner_team",
    "expected_duplicate_id",
    "notes",
}


def load_jsonl(path: Path, errors: list[str]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not path.exists():
        errors.append(f"Missing file: {path}")
        return records
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                errors.append(f"{path.name}:{line_no}: invalid JSON ({exc.msg})")
                continue
            if not isinstance(obj, dict):
                errors.append(f"{path.name}:{line_no}: expected JSON object")
                continue
            records.append(obj)
    return records


def validate_service_catalog(errors: list[str]) -> dict[str, dict[str, Any]]:
    if not SERVICE_CATALOG_PATH.exists():
        errors.append(f"Missing file: {SERVICE_CATALOG_PATH}")
        return {}
    try:
        catalog = json.loads(SERVICE_CATALOG_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        errors.append(f"{SERVICE_CATALOG_PATH.name}: invalid JSON ({exc.msg})")
        return {}

    if not isinstance(catalog, dict):
        errors.append(f"{SERVICE_CATALOG_PATH.name}: top-level value must be an object")
        return {}

    if len(catalog) < 10:
        errors.append(f"{SERVICE_CATALOG_PATH.name}: expected >= 10 components, found {len(catalog)}")

    for comp, entry in catalog.items():
        if comp != comp.strip().lower():
            errors.append(f"{SERVICE_CATALOG_PATH.name}: component key '{comp}' should be lowercase trimmed")
        if not isinstance(entry, dict):
            errors.append(f"{SERVICE_CATALOG_PATH.name}: entry '{comp}' must be an object")
            continue
        missing = sorted(REQUIRED_CATALOG_FIELDS - set(entry.keys()))
        if missing:
            errors.append(f"{SERVICE_CATALOG_PATH.name}: '{comp}' missing fields: {', '.join(missing)}")
        sla = entry.get("sla_hours")
        if not isinstance(sla, (int, float)) or isinstance(sla, bool) or sla <= 0:
            errors.append(f"{SERVICE_CATALOG_PATH.name}: '{comp}' sla_hours must be a positive number")
        for key in ("owner_team", "slack_channel", "escalation_contact"):
            val = entry.get(key)
            if key in entry and (not isinstance(val, str) or not val.strip()):
                errors.append(f"{SERVICE_CATALOG_PATH.name}: '{comp}' {key} must be a non-empty string")

    return catalog


def validate_known_issues(
    catalog: dict[str, dict[str, Any]], errors: list[str]
) -> set[str]:
    issues = load_jsonl(KNOWN_ISSUES_PATH, errors)
    if len(issues) < 12:
        errors.append(f"{KNOWN_ISSUES_PATH.name}: expected >= 12 known issues, found {len(issues)}")

    seen_ids: set[str] = set()
    for idx, issue in enumerate(issues, start=1):
        missing = sorted(REQUIRED_ISSUE_FIELDS - set(issue.keys()))
        if missing:
            errors.append(f"{KNOWN_ISSUES_PATH.name} row {idx}: missing fields: {', '.join(missing)}")
            continue

        issue_id = issue["issue_id"]
        if not isinstance(issue_id, str) or not issue_id.strip():
            errors.append(f"{KNOWN_ISSUES_PATH.name} row {idx}: issue_id must be a non-empty string")
        elif issue_id in seen_ids:
            errors.append(f"{KNOWN_ISSUES_PATH.name}: duplicate issue_id '{issue_id}'")
        else:
            seen_ids.add(issue_id)

        keywords = issue["keywords"]
        if not isinstance(keywords, list) or not keywords or not all(
            isinstance(k, str) and k.strip() for k in keywords
        ):
            errors.append(f"{KNOWN_ISSUES_PATH.name} '{issue_id}': keywords must be a non-empty string list")

        comp = issue["component"]
        if catalog and comp not in catalog:
            errors.append(
                f"{KNOWN_ISSUES_PATH.name} '{issue_id}': component '{comp}' not found in service_catalog.json"
            )

        status = issue["status"]
        if status not in VALID_ISSUE_STATUSES:
            errors.append(
                f"{KNOWN_ISSUES_PATH.name} '{issue_id}': invalid status '{status}'"
            )

    return seen_ids


def validate_eval_cases(
    catalog: dict[str, dict[str, Any]],
    known_issue_ids: set[str],
    errors: list[str],
) -> int:
    cases = load_jsonl(EVAL_CASES_PATH, errors)
    if len(cases) < 12:
        errors.append(f"{EVAL_CASES_PATH.name}: expected >= 12 eval cases, found {len(cases)}")

    known_teams = {entry["owner_team"] for entry in catalog.values() if isinstance(entry, dict) and "owner_team" in entry}
    known_teams.add(FALLBACK_OWNER_TEAM)

    seen_ids: set[str] = set()
    for idx, case in enumerate(cases, start=1):
        missing = sorted(REQUIRED_EVAL_FIELDS - set(case.keys()))
        if missing:
            errors.append(f"{EVAL_CASES_PATH.name} row {idx}: missing fields: {', '.join(missing)}")
            continue

        case_id = case["id"]
        if not isinstance(case_id, str) or not case_id.strip():
            errors.append(f"{EVAL_CASES_PATH.name} row {idx}: id must be a non-empty string")
        elif case_id in seen_ids:
            errors.append(f"{EVAL_CASES_PATH.name}: duplicate id '{case_id}'")
        else:
            seen_ids.add(case_id)

        if case["difficulty"] not in VALID_DIFFICULTIES:
            errors.append(
                f"{EVAL_CASES_PATH.name} '{case_id}': invalid difficulty '{case['difficulty']}'"
            )

        if case["expected_severity"] not in VALID_SEVERITIES:
            errors.append(
                f"{EVAL_CASES_PATH.name} '{case_id}': invalid expected_severity '{case['expected_severity']}'"
            )

        tools = case["expected_tools"]
        if not isinstance(tools, list) or not tools or not set(tools).issubset(VALID_TOOLS):
            errors.append(
                f"{EVAL_CASES_PATH.name} '{case_id}': invalid expected_tools {tools!r}"
            )

        owner = case["expected_owner_team"]
        if known_teams and owner not in known_teams:
            errors.append(
                f"{EVAL_CASES_PATH.name} '{case_id}': expected_owner_team '{owner}' not in catalog or fallback"
            )

        dup = case["expected_duplicate_id"]
        if dup is not None and dup not in known_issue_ids:
            errors.append(
                f"{EVAL_CASES_PATH.name} '{case_id}': expected_duplicate_id '{dup}' not found in known_issues.jsonl"
            )

        if not isinstance(case["bug_report"], str) or len(case["bug_report"].strip()) < 20:
            errors.append(
                f"{EVAL_CASES_PATH.name} '{case_id}': bug_report is missing or too short"
            )

    return len(cases)


def main() -> int:
    errors: list[str] = []
    catalog = validate_service_catalog(errors)
    known_issue_ids = validate_known_issues(catalog, errors)
    eval_count = validate_eval_cases(catalog, known_issue_ids, errors)

    if errors:
        print("Data validation FAILED:")
        for err in errors:
            print(f"  - {err}")
        return 1

    print("Data validation PASSED:")
    print(f"  - service_catalog.json: {len(catalog)} components")
    print(f"  - known_issues.jsonl:   {len(known_issue_ids)} known issues")
    print(f"  - eval_cases.jsonl:     {eval_count} eval cases")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
