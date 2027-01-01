"""Multi-step Bug Triage Agent using LangChain and Gemini."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from agent.tools import ALL_TOOLS, PROJECT_ROOT, TOOLS_BY_NAME

DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_REQUEST_DELAY = 4.2
DEFAULT_MAX_STEPS = 10
DEFAULT_MAX_RETRIES = 5
DEFAULT_TRACES_PATH = PROJECT_ROOT / "results" / "agent_traces.jsonl"

# ---------------------------------------------------------------------------
# System Prompt Customization
# ---------------------------------------------------------------------------
# Edit this prompt to adjust routing policy, severity definitions, or output
# formatting rules. Keep the four numbered requirements intact if running
# eval/run_eval.py, since the harness checks tool usage and strict schema.
SYSTEM_PROMPT = """You are a Bug Triage Agent that converts raw developer bug reports into validated JSON tickets.

Follow these rules in order:
1. Required lookups: Always call BOTH `search_known_issues` and `lookup_service_owner` before drafting the ticket.
   - Pass concise symptom keywords (including error codes and feature names) to `search_known_issues`.
   - Pass the primary failing component identifier (lowercase, e.g., `auth`, `billing`, `checkout`) to `lookup_service_owner`. If multiple components are mentioned, choose the component where the failure originates.
2. Severity rubric (lowercase enum only):
   - `critical`: production outage, security breach, data loss, or billing double-charge.
   - `high`: core user flow is broken for many users with no workaround.
   - `medium`: partial degradation or bug where a documented workaround exists.
   - `low`: cosmetic, visual alignment, copy, or minor UI issue with no functional impact.
3. Grounding rule: Do not invent facts, stack traces, issue IDs, SLA numbers, or team names not present in the bug report or tool outputs.
   - Set `owner_team` directly from `lookup_service_owner` (including `platform-triage` on `UNKNOWN_COMPONENT`).
   - Set `duplicate_id` to the exact matching `issue_id` from `search_known_issues` if the bug matches an existing issue, otherwise `null`. Do not force a match when `search_known_issues` returns `NO_MATCH`.
4. Schema validation: Call `validate_ticket_schema` with your exact raw JSON ticket string before returning your final answer. If validation returns `INVALID`, fix the reported errors and call `validate_ticket_schema` again until it returns `VALID`.

Final response format:
Return ONLY the validated raw JSON object (no markdown fences, no surrounding prose) with these exact 7 keys:
- `severity` (string: `critical` | `high` | `medium` | `low`)
- `component` (string)
- `summary` (string: concise single-sentence summary grounded in the report)
- `repro_steps` (array of non-empty strings derived strictly from the report)
- `suggested_fix` (string: practical next step grounded in the report or known-issue root cause)
- `owner_team` (string from `lookup_service_owner`)
- `duplicate_id` (string issue ID or `null`)
"""

_RETRY_AFTER_RE = re.compile(r"retry(?:\s+in)?\s+([0-9]+(?:\.[0-9]+)?)\s*s", re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)


@dataclass
class TraceStep:
    """Single intermediate tool-call record captured during agent execution."""

    step: int
    tool_name: str
    tool_input: Any
    tool_output: str
    timestamp_ms: int
    case_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "step": self.step,
            "tool_name": self.tool_name,
            "tool_input": self.tool_input,
            "tool_output": self.tool_output,
            "timestamp_ms": self.timestamp_ms,
        }
        if self.case_id is not None:
            payload["case_id"] = self.case_id
        return payload


@dataclass
class TriageResult:
    """Result returned after running the agent loop on a single bug report."""

    raw_output: str
    ticket: dict[str, Any] | None
    traces: list[TraceStep] = field(default_factory=list)
    error: str | None = None

    @property
    def tools_called(self) -> list[str]:
        return [t.tool_name for t in self.traces]


def extract_text_content(content: Any) -> str:
    """Normalize LangChain AIMessage.content (str or content-block list) to text."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(parts).strip()
    return str(content).strip()


def parse_json_output(raw_text: str) -> dict[str, Any] | None:
    """Parse a JSON object from the model's final text (handling optional code fences)."""
    cleaned = raw_text.strip()
    if not cleaned:
        return None
    fence_match = _CODE_FENCE_RE.match(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def append_traces(traces: list[TraceStep], traces_path: Path = DEFAULT_TRACES_PATH) -> None:
    """Append structured trace records as JSONL."""
    traces_path.parent.mkdir(parents=True, exist_ok=True)
    with traces_path.open("a", encoding="utf-8") as fh:
        for entry in traces:
            fh.write(json.dumps(entry.to_dict()) + "\n")


def _is_retryable_error(exc: Exception) -> bool:
    message = str(exc).lower()
    markers = (
        "429",
        "resource_exhausted",
        "rate limit",
        "quota",
        "500",
        "503",
        "504",
        "unavailable",
        "deadline exceeded",
        "timeout",
    )
    return any(marker in message for marker in markers)


def _retry_wait_seconds(exc: Exception, attempt: int, base_delay: float) -> float:
    match = _RETRY_AFTER_RE.search(str(exc))
    if match:
        return max(float(match.group(1)) + 1.0, base_delay)
    return min(base_delay * (2**attempt), 60.0)


class BugTriageAgent:
    """Tool-calling Bug Triage Agent backed by Gemini via LangChain."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        temperature: float = 0.0,
        request_delay: float = DEFAULT_REQUEST_DELAY,
        max_steps: int = DEFAULT_MAX_STEPS,
        max_retries: int = DEFAULT_MAX_RETRIES,
    ) -> None:
        resolved_key = api_key or os.getenv("GEMINI_API_KEY")
        if not resolved_key or resolved_key == "your_key_here":
            raise ValueError(
                "GEMINI_API_KEY is missing or still set to the placeholder 'your_key_here'. "
                "Update your .env file before running the agent."
            )

        self.model = model
        self.request_delay = max(0.0, request_delay)
        self.max_steps = max_steps
        self.max_retries = max_retries
        self._last_request_ts = 0.0

        llm = ChatGoogleGenerativeAI(
            model=model,
            temperature=temperature,
            google_api_key=resolved_key,
        )
        self._llm_with_tools = llm.bind_tools(ALL_TOOLS)

    def _invoke_with_rate_limit(self, messages: list[Any]) -> AIMessage:
        for attempt in range(self.max_retries + 1):
            elapsed = time.monotonic() - self._last_request_ts
            if self._last_request_ts > 0 and elapsed < self.request_delay:
                time.sleep(self.request_delay - elapsed)

            try:
                self._last_request_ts = time.monotonic()
                response = self._llm_with_tools.invoke(messages)
                return response
            except Exception as exc:  # noqa: BLE001
                if attempt >= self.max_retries or not _is_retryable_error(exc):
                    raise
                wait_s = _retry_wait_seconds(exc, attempt, max(self.request_delay, 2.0))
                print(
                    f"[retry {attempt + 1}/{self.max_retries}] transient error; "
                    f"sleeping {wait_s:.1f}s ({type(exc).__name__})"
                )
                time.sleep(wait_s)

        raise RuntimeError("Exceeded maximum retry attempts.")

    def triage(
        self,
        bug_report: str,
        case_id: str | None = None,
        traces_path: Path | None = DEFAULT_TRACES_PATH,
    ) -> TriageResult:
        """Run the multi-step triage loop on a single bug report."""
        messages: list[Any] = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=f"Triage this bug report:\n\n{bug_report.strip()}"),
        ]
        traces: list[TraceStep] = []
        step_counter = 0

        try:
            for _ in range(self.max_steps):
                ai_message = self._invoke_with_rate_limit(messages)
                messages.append(ai_message)

                tool_calls = getattr(ai_message, "tool_calls", None) or []
                if not tool_calls:
                    raw_output = extract_text_content(ai_message.content)
                    ticket = parse_json_output(raw_output)
                    if traces_path is not None and traces:
                        append_traces(traces, traces_path)
                    return TriageResult(
                        raw_output=raw_output,
                        ticket=ticket,
                        traces=traces,
                    )

                for call in tool_calls:
                    step_counter += 1
                    tool_name = str(call.get("name", ""))
                    tool_args = call.get("args", {})
                    call_id = str(call.get("id", f"call-{step_counter}"))

                    selected = TOOLS_BY_NAME.get(tool_name)
                    if selected is None:
                        output_str = f"ERROR: Unknown tool '{tool_name}'"
                    else:
                        try:
                            output = selected.invoke(tool_args)
                            output_str = str(output)
                        except Exception as exc:  # noqa: BLE001
                            output_str = f"ERROR: {type(exc).__name__}: {exc}"

                    traces.append(
                        TraceStep(
                            step=step_counter,
                            tool_name=tool_name,
                            tool_input=tool_args,
                            tool_output=output_str,
                            timestamp_ms=int(time.time() * 1000),
                            case_id=case_id,
                        )
                    )
                    messages.append(
                        ToolMessage(content=output_str, tool_call_id=call_id)
                    )

            if traces_path is not None and traces:
                append_traces(traces, traces_path)
            return TriageResult(
                raw_output="",
                ticket=None,
                traces=traces,
                error=f"Exceeded max_steps ({self.max_steps}) without final JSON response.",
            )
        except Exception as exc:  # noqa: BLE001
            if traces_path is not None and traces:
                append_traces(traces, traces_path)
            return TriageResult(
                raw_output="",
                ticket=None,
                traces=traces,
                error=f"{type(exc).__name__}: {exc}",
            )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the Bug Triage Agent on a single bug report.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--report", help="Raw bug report text.")
    source.add_argument("--report-file", type=Path, help="Path to a text file containing the bug report.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Gemini model name (default: {DEFAULT_MODEL}).")
    parser.add_argument(
        "--request-delay",
        type=float,
        default=DEFAULT_REQUEST_DELAY,
        help=f"Minimum delay in seconds between LLM requests (default: {DEFAULT_REQUEST_DELAY}).",
    )
    parser.add_argument(
        "--traces-path",
        type=Path,
        default=DEFAULT_TRACES_PATH,
        help="Path to append JSONL trace steps.",
    )
    return parser


def main() -> int:
    load_dotenv(PROJECT_ROOT / ".env")
    args = _build_parser().parse_args()

    bug_report = args.report if args.report is not None else args.report_file.read_text(encoding="utf-8")
    agent = BugTriageAgent(model=args.model, request_delay=args.request_delay)
    result = agent.triage(bug_report, case_id="cli", traces_path=args.traces_path)

    if result.error:
        print(f"Error: {result.error}")
        return 1

    print(result.raw_output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
