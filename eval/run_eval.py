"""Automated evaluation harness for the Bug Triage Agent."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.tools import validate_ticket_dict  # noqa: E402
from agent.triage_agent import (  # noqa: E402
    DEFAULT_MODEL,
    DEFAULT_REQUEST_DELAY,
    BugTriageAgent,
    TraceStep,
)

DEFAULT_EVAL_FILE = PROJECT_ROOT / "data" / "eval_cases.jsonl"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results"
REQUIRED_EVAL_TOOLS = frozenset(
    {"search_known_issues", "lookup_service_owner", "validate_ticket_schema"}
)


def load_eval_cases(path: Path) -> list[dict[str, Any]]:
    """Load evaluation cases from a JSONL file."""
    cases: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                cases.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path} line {line_no}: {exc}") from exc
    return cases


def score_case(
    case: dict[str, Any],
    ticket: dict[str, Any] | None,
    tools_called: list[str],
) -> dict[str, Any]:
    """Deterministically score a single agent result across the 4 checks."""
    expected_tools = set(case.get("expected_tools") or REQUIRED_EVAL_TOOLS)
    tools_set = set(tools_called)
    tools_used_correctly = expected_tools.issubset(tools_set)

    if ticket is not None:
        valid_schema, schema_errors = validate_ticket_dict(ticket)
    else:
        valid_schema, schema_errors = False, ["final output could not be parsed as a JSON object"]

    actual_severity = ticket.get("severity") if isinstance(ticket, dict) else None
    severity_match = actual_severity == case["expected_severity"]

    actual_owner = ticket.get("owner_team") if isinstance(ticket, dict) else None
    actual_dup = ticket.get("duplicate_id") if isinstance(ticket, dict) else None
    routing_match = (
        actual_owner == case["expected_owner_team"]
        and actual_dup == case["expected_duplicate_id"]
    )

    checks = {
        "tools_used_correctly": tools_used_correctly,
        "valid_schema": valid_schema,
        "severity_match": severity_match,
        "routing_match": routing_match,
    }
    passed = all(checks.values())

    return {
        "passed": passed,
        "status": "PASS" if passed else "FAIL",
        "checks": checks,
        "schema_errors": schema_errors,
        "missing_tools": sorted(expected_tools - tools_set),
        "actual": {
            "severity": actual_severity,
            "owner_team": actual_owner,
            "duplicate_id": actual_dup,
        },
        "expected": {
            "severity": case["expected_severity"],
            "owner_team": case["expected_owner_team"],
            "duplicate_id": case["expected_duplicate_id"],
        },
    }


def _format_trace_summary(traces: list[dict[str, Any]]) -> str:
    if not traces:
        return "(no tool calls recorded)"
    parts: list[str] = []
    for t in traces:
        out_preview = str(t.get("tool_output", "")).replace("\n", " ")
        if len(out_preview) > 90:
            out_preview = out_preview[:87] + "..."
        parts.append(f"step {t['step']}: {t['tool_name']}({json.dumps(t['tool_input'])}) -> {out_preview}")
    return " | ".join(parts)


def print_report(results: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    """Print a tabular summary and top failing cases."""
    header = (
        f"{'ID':<8} {'Difficulty':<19} {'Status':<6} "
        f"{'Tools':<6} {'Schema':<6} {'Sev':<6} {'Route':<6}"
    )
    print("\n" + header)
    print("-" * len(header))
    for row in results:
        checks = row["checks"]
        mark = lambda ok: "ok" if ok else "FAIL"  # noqa: E731
        print(
            f"{row['id']:<8} {row['difficulty']:<19} {row['status']:<6} "
            f"{mark(checks['tools_used_correctly']):<6} {mark(checks['valid_schema']):<6} "
            f"{mark(checks['severity_match']):<6} {mark(checks['routing_match']):<6}"
        )

    total = summary["total_cases"]
    passed = summary["passed_cases"]
    rate = summary["pass_rate"] * 100
    print(f"\nOverall: {passed}/{total} passed ({rate:.1f}%)")
    print("Check breakdown:")
    for check_name, stats in summary["check_breakdown"].items():
        print(
            f"  - {check_name:<22} {stats['passed']}/{total} ({stats['rate'] * 100:.1f}%)"
        )

    failures = [r for r in results if not r["passed"]]
    if failures:
        print("\nTop failing cases:")
        for row in failures[:5]:
            failed_checks = [k for k, v in row["checks"].items() if not v]
            print(f"\n  {row['id']} ({row['difficulty']}) failed: {', '.join(failed_checks)}")
            if row.get("error"):
                print(f"    error: {row['error']}")
            if row["missing_tools"]:
                print(f"    missing_tools: {', '.join(row['missing_tools'])}")
            if row["schema_errors"]:
                print(f"    schema_errors: {'; '.join(row['schema_errors'])}")
            print(
                f"    severity: expected={row['expected']['severity']!r}, "
                f"actual={row['actual']['severity']!r}"
            )
            print(
                f"    routing:  expected=({row['expected']['owner_team']!r}, "
                f"{row['expected']['duplicate_id']!r}), "
                f"actual=({row['actual']['owner_team']!r}, {row['actual']['duplicate_id']!r})"
            )
            print(f"    trace:    {_format_trace_summary(row['trace_summary'])}")


def build_summary(
    results: list[dict[str, Any]],
    model: str,
    request_delay: float,
) -> dict[str, Any]:
    """Compute aggregate pass rate, per-check breakdown, and per-difficulty breakdown."""
    total = len(results)
    passed = sum(1 for r in results if r["passed"])

    check_names = (
        "tools_used_correctly",
        "valid_schema",
        "severity_match",
        "routing_match",
    )
    check_breakdown: dict[str, dict[str, Any]] = {}
    for name in check_names:
        c_pass = sum(1 for r in results if r["checks"][name])
        check_breakdown[name] = {
            "passed": c_pass,
            "failed": total - c_pass,
            "rate": round(c_pass / total, 4) if total else 0.0,
        }

    difficulty_breakdown: dict[str, dict[str, Any]] = {}
    for row in results:
        diff = row["difficulty"]
        bucket = difficulty_breakdown.setdefault(diff, {"passed": 0, "total": 0})
        bucket["total"] += 1
        if row["passed"]:
            bucket["passed"] += 1
    for bucket in difficulty_breakdown.values():
        bucket["rate"] = round(bucket["passed"] / bucket["total"], 4) if bucket["total"] else 0.0

    return {
        "model": model,
        "request_delay_seconds": request_delay,
        "total_cases": total,
        "passed_cases": passed,
        "failed_cases": total - passed,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "check_breakdown": check_breakdown,
        "difficulty_breakdown": difficulty_breakdown,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the 12-case Bug Triage evaluation harness.")
    parser.add_argument("--eval-file", type=Path, default=DEFAULT_EVAL_FILE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--request-delay",
        type=float,
        default=DEFAULT_REQUEST_DELAY,
        help=f"Minimum seconds between LLM calls (default: {DEFAULT_REQUEST_DELAY}).",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on number of cases to run.")
    return parser


def main() -> int:
    load_dotenv(PROJECT_ROOT / ".env")
    args = _build_parser().parse_args()

    cases = load_eval_cases(args.eval_file)
    if args.limit is not None:
        cases = cases[: max(0, args.limit)]

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    traces_path = output_dir / "agent_traces.jsonl"
    results_path = output_dir / "eval_results.json"
    summary_path = output_dir / "eval_summary.json"

    # Start each evaluation run with a fresh trace log.
    traces_path.write_text("", encoding="utf-8")

    agent = BugTriageAgent(model=args.model, request_delay=args.request_delay)

    results: list[dict[str, Any]] = []
    for idx, case in enumerate(cases, start=1):
        case_id = case["id"]
        print(f"[{idx}/{len(cases)}] Running {case_id} ({case['difficulty']})...")
        triage_result = agent.triage(
            case["bug_report"],
            case_id=case_id,
            traces_path=traces_path,
        )
        scored = score_case(case, triage_result.ticket, triage_result.tools_called)
        trace_dicts = [t.to_dict() for t in triage_result.traces]

        record: dict[str, Any] = {
            "id": case_id,
            "difficulty": case["difficulty"],
            "notes": case.get("notes", ""),
            "tools_called": triage_result.tools_called,
            "raw_output": triage_result.raw_output,
            "ticket": triage_result.ticket,
            "error": triage_result.error,
            "trace_summary": trace_dicts,
            **scored,
        }
        results.append(record)
        print(f"    -> {record['status']} (tools={len(trace_dicts)})")

    summary = build_summary(results, model=args.model, request_delay=args.request_delay)

    results_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print_report(results, summary)
    print(f"\nSaved results to {results_path}")
    print(f"Saved summary to {summary_path}")
    print(f"Saved traces to  {traces_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
