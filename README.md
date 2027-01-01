# Bug Triage Agent

Multi-step bug triage workflow built with LangChain and `gemini-3.5-flash-lite`. It takes a raw bug report, searches a local known-issues file for duplicates, looks up component ownership and SLA data, validates the JSON ticket, and writes a step-by-step trace of every tool call.

On the 12-case eval set, the agent scored **11/12 (91.7%)** — 100% on tool usage, schema validity, and routing, with one severity over-escalation on `EVAL-03`.

## Tools & Customization

Three LangChain `@tool` functions live in [agent/tools.py](agent/tools.py):

- `search_known_issues(query)` — scores phrase and non-stopword token overlap against [data/known_issues.jsonl](data/known_issues.jsonl) (14 known bugs). Returns the top matches with ID, title, component, status, score, and root cause, or `NO_MATCH` if nothing clears the threshold.
- `lookup_service_owner(component)` — checks [data/service_catalog.json](data/service_catalog.json) (12 components) and returns `owner_team`, `slack_channel`, `sla_hours`, and `escalation_contact`. Unknown components return `UNKNOWN_COMPONENT` with fallback owner `platform-triage`.
- `validate_ticket_schema(ticket_json)` — parses raw JSON directly (no markdown fences) and enforces exact keys (`severity`, `component`, `summary`, `repro_steps`, `suggested_fix`, `owner_team`, `duplicate_id`), lowercase severity enum, and a non-empty list of non-empty strings for `repro_steps`.

Rather than passing a bug report to a single prompt and hoping for valid JSON, [agent/triage_agent.py](agent/triage_agent.py) runs a bounded tool-calling loop governed by `SYSTEM_PROMPT`. Four rules are pinned in the prompt:

1. Call both `search_known_issues` and `lookup_service_owner` before drafting the ticket. When multiple components show up in a report, pass the one where the failure starts.
2. Assign severity from a fixed rubric: `critical` (production outage, security breach, data loss, or billing double-charge), `high` (core flow broken for many users with no workaround), `medium` (partial degradation or documented workaround), `low` (cosmetic/UI with no functional impact).
3. Ground every field in the bug report or tool output. Copy `owner_team` from `lookup_service_owner`, set `duplicate_id` to `null` when `search_known_issues` returns `NO_MATCH`, and do not make up IDs, stack traces, or SLA numbers.
4. Run `validate_ticket_schema` against the raw JSON string before finishing, and fix anything marked `INVALID`.

The loop logs each call (`step`, `tool_name`, `tool_input`, `tool_output`, `timestamp_ms`, `case_id`) to [results/agent_traces.jsonl](results/agent_traces.jsonl). It spaces LLM requests by `--request-delay` (default `4.2` seconds) and retries up to 5 times with exponential backoff on 429 or transient 5xx/timeout errors.

## Eval Results

Output from [eval/run_eval.py](eval/run_eval.py) against `gemini-3.5-flash-lite` (`--request-delay 4.2`, total runtime `2m31s`, zero 429 retries). Full per-case outputs live in [results/eval_results.json](results/eval_results.json) and aggregates in [results/eval_summary.json](results/eval_summary.json).

| Metric | Result |
| :--- | :--- |
| Model | `gemini-3.5-flash-lite` |
| Total cases | 12 |
| Passed | 11 |
| Failed | 1 |
| Pass rate | 91.7% (`0.9167`) |

Check-level breakdown:

| Check | Passed | Failed | Rate |
| :--- | :--- | :--- | :--- |
| `tools_used_correctly` | 12 | 0 | 100.0% |
| `valid_schema` | 12 | 0 | 100.0% |
| `severity_match` | 11 | 1 | 91.7% |
| `routing_match` | 12 | 0 | 100.0% |

Breakdown by difficulty:

| Difficulty | Passed | Total | Rate |
| :--- | :--- | :--- | :--- |
| `easy` | 2 | 3 | 66.7% |
| `duplicate-match` | 3 | 3 | 100.0% |
| `ambiguous-severity` | 2 | 2 | 100.0% |
| `multi-component` | 2 | 2 | 100.0% |
| `unknown-component` | 2 | 2 | 100.0% |

## Sample Trace (`EVAL-04`)

Verbatim lines from [results/agent_traces.jsonl](results/agent_traces.jsonl) for `EVAL-04` (a duplicate-match billing report):

```json
{"step": 1, "tool_name": "search_known_issues", "tool_input": {"query": "double charged stripe retry timeout idempotency key billing"}, "tool_output": "- KI-102 | Duplicate invoice charge on Stripe retry timeout | component=billing | status=investigating | score=8.5 | root_cause=Retry worker regenerated a new idempotency key after HTTP read timeouts instead of reusing the invoice key.", "timestamp_ms": 1798826728070, "case_id": "EVAL-04"}
{"step": 2, "tool_name": "lookup_service_owner", "tool_input": {"component": "billing"}, "tool_output": "{\"component\": \"billing\", \"owner_team\": \"revenue-engineering\", \"slack_channel\": \"#team-billing\", \"sla_hours\": 2, \"escalation_contact\": \"@billing-oncall\"}", "timestamp_ms": 1798826728071, "case_id": "EVAL-04"}
{"step": 3, "tool_name": "validate_ticket_schema", "tool_input": {"ticket_json": "{\n  \"severity\": \"critical\",\n  \"component\": \"billing\",\n  \"summary\": \"Annual plan customers are double charged during card renewal due to a Stripe retry timeout generating a new idempotency key.\",\n  \"repro_steps\": [\n    \"Initiate card renewal for an annual plan customer\",\n    \"Trigger a Stripe retry timeout during the invoice charge\",\n    \"Observe the billing service retry with a new idempotency key resulting in duplicate charges\"\n  ],\n  \"suggested_fix\": \"Ensure the retry worker reuses the original invoice idempotency key on HTTP read timeouts instead of generating a new one.\",\n  \"owner_team\": \"revenue-engineering\",\n  \"duplicate_id\": \"KI-102\"\n}"}, "tool_output": "VALID", "timestamp_ms": 1798826732513, "case_id": "EVAL-04"}
```

Step 1 pulled `KI-102` and its root cause, step 2 resolved `billing` to `revenue-engineering`, and step 3 verified the ticket before returning it. Notice `suggested_fix` reuses the actual root cause from `KI-102` instead of guessing.

## Failure Analysis & Limitations

**`EVAL-03` (`easy`) — `severity_match` failed (`expected="high"`, `actual="critical"`).**
Every other check on `EVAL-03` passed: it called all three tools, returned valid JSON, avoided a false match against `KI-108` (SMTP plus-sign emails), routed to `messaging-platform`, and left `duplicate_id` as `null`. The report said SMS 2FA codes stopped sending for all US carriers, blocking login for users with SMS 2FA enabled. My label was `high` ("core user flow broken for many users"), while the model marked it `critical`. That is a fair ambiguity in the current rubric—it does not draw a hard line between a regional/single-factor login outage and a full platform outage. Adding one contrasting example for each level in `SYSTEM_PROMPT` should fix that.

**Runtime warning on sampling.**
`langchain-google-genai` prints a `UserWarning` on startup noting that `gemini-3.5-flash-lite` uses fixed sampling defaults and ignores the `temperature` argument. Setting `temperature=0` does not guarantee deterministic outputs across repeated runs.

**Dataset scope.**
Twelve eval cases, 12 catalog entries, and 14 known issues are enough to smoke-test the tool-calling loop, fallback routing, and schema validator, not to characterize real production triage accuracy. Keyword overlap in `search_known_issues` also misses paraphrases that share no tokens with an issue's keywords or title; a real tracker would need embeddings or BM25 alongside keyword rules.

## Repo Layout & How to Run

```text
.
├── agent/
│   ├── __init__.py
│   ├── tools.py              # search_known_issues, lookup_service_owner, validate_ticket_schema
│   └── triage_agent.py       # SYSTEM_PROMPT, Gemini tool-calling loop, JSONL tracing, CLI
├── data/
│   ├── eval_cases.jsonl      # 12 evaluation cases
│   ├── known_issues.jsonl    # 14 known bugs
│   └── service_catalog.json  # 12 components -> owner team, Slack, SLA, escalation
├── eval/
│   ├── __init__.py
│   └── run_eval.py           # 4-check eval runner
├── results/
│   ├── agent_traces.jsonl    # 36 tool-call records from the 12-case run
│   ├── eval_results.json     # Per-case outputs, scores, and trace summaries
│   └── eval_summary.json     # Aggregate pass rate and breakdowns
├── scripts/
│   └── validate_data.py      # Stdlib check for JSON/JSONL syntax, IDs, and enums
├── .env.example
├── .gitignore                # Ignores .env and Python cache files
├── requirements.txt
└── README.md
```

Install dependencies (requirements listed in [requirements.txt](requirements.txt)):

```bash
pip install -r requirements.txt
```

Copy [.env.example](.env.example) to `.env` and add your key (`.env` is listed in [.gitignore](.gitignore) and untracked):

```env
GEMINI_API_KEY=your_key_here
```

Validate the local data files (stdlib only, no API key needed):

```bash
python scripts/validate_data.py
```

Run the 12-case eval harness:

```bash
python eval/run_eval.py
```

Useful flags: `--request-delay 4.2`, `--limit <n>`, `--model <name>`, `--eval-file <path>`, `--output-dir <path>`.

To triage one bug report directly from the command line:

```bash
python -m agent.triage_agent --report "OAuth token refresh returns 401 after minor client clock skew."
```
