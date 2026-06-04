"""The ReAct-style agent loop.

Plan -> emit JSON action -> dispatch tool -> observe -> next iteration.
Bounded by a hard step cap so the agent cannot run forever. Tool failures are
caught and fed back as observations (never crash). Retries with exponential
backoff for transient failures of read tools.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from ..agent.prompts import (
    OBSERVATION_TEMPLATE,
    build_system_prompt,
    render_state_summary,
)
from ..agent.schema import DischargeSummary, Sourced
from ..agent.trace import Trace, TraceStep
from ..ingest.index import DocumentIndex
from ..llm.client import LLMClient, Message
from ..tools.registry import AgentState, ToolResult, build_registry

MAX_STEPS_DEFAULT = 24
MAX_RETRIES_PER_CALL = 2


@dataclass
class RunResult:
    summary: DischargeSummary
    flags: list[str]
    trace: Trace
    finalized: bool
    step_count: int
    terminated_reason: str


def _missing_filled(s: DischargeSummary) -> tuple[list[str], list[str]]:
    fields = ["patient_name", "age", "sex", "mrn", "admission_date", "discharge_date",
              "principal_diagnosis", "hospital_course", "allergies",
              "follow_up_instructions", "discharge_condition"]
    filled, missing = [], []
    for f in fields:
        v: Sourced = getattr(s, f)
        if v.status == "confirmed" and v.value:
            filled.append(f)
        else:
            missing.append(f"{f}({v.status})")
    # lists
    if s.discharge_medications:
        filled.append(f"discharge_meds({len(s.discharge_medications)})")
    if s.admission_medications:
        filled.append(f"admission_meds({len(s.admission_medications)})")
    if s.medication_changes:
        filled.append(f"med_changes({len(s.medication_changes)})")
    if s.pending_results:
        filled.append(f"pending_results({len(s.pending_results)})")
    return missing, filled


def _summarize_result(action: str, res: ToolResult) -> str:
    if not res.ok:
        return f"ERROR: {res.error}"
    if action == "search_documents":
        hits = res.data or []
        return f"{len(hits)} hits: " + "; ".join(
            f"p{h['page']}({h['doc_type']}, score={h['score']})" for h in hits[:5]
        )
    if action == "read_page":
        d = res.data or {}
        text = (d.get("text") or "")
        return f"page {d.get('page')} ({d.get('doc_type')}): {text[:300]}{'…' if len(text) > 300 else ''}"
    if action == "list_doc_types":
        return ", ".join(f"{k}:{len(v)}" for k, v in (res.data or {}).items())
    if action == "record_field":
        return f"recorded {res.data}"
    if action == "record_medication":
        return f"recorded med {res.data}"
    if action == "reconcile_medications":
        return f"reconciled, {res.data.get('changes', 0)} changes"
    if action == "check_drug_interactions":
        d = res.data or {}
        return (f"checked {len(d.get('checked', []))} drugs, "
                f"{len(d.get('findings', []))} interactions flagged")
    if action == "flag_for_clinician":
        return f"flagged: {res.data.get('flagged')}"
    if action == "mark_conflict":
        return f"conflict recorded on {res.data.get('field')}"
    if action == "finalize":
        missing = res.data.get("missing_required", [])
        return f"finalized. Missing required: {missing or 'none'}"
    return json.dumps(res.data)[:300]


def _parse_action_json(raw: str) -> dict:
    """Extract a JSON object from the LLM response, tolerating prose."""
    raw = raw.strip()
    if raw.startswith("```"):
        # strip code fences
        raw = raw.strip("`")
        if raw.lower().startswith("json"):
            raw = raw[4:]
        raw = raw.strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    # find first { ... } block
    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        try:
            return json.loads(raw[start:end + 1])
        except json.JSONDecodeError:
            pass
    raise ValueError(f"LLM did not return parseable JSON action:\n{raw[:500]}")


def _autodetect_field_hints(index: DocumentIndex) -> dict[str, str]:
    """Cheap keyword/regex scans across pages to suggest where each field likely
    lives. The agent must still read_page and cite — this is planning help, not
    a source of truth."""
    import re
    hints: dict[str, str] = {}
    for p in index.pages:
        tl = p.text.lower()
        if p.doc_type == "discharge_summary" and "principal_diagnosis" not in hints:
            hints["principal_diagnosis"] = f"page {p.page_number} (top of discharge note)"
        if ("course" in tl and "hospital" in tl) and "hospital_course" not in hints:
            hints["hospital_course"] = f"page {p.page_number} (look for 'COURSE IN THE HOSPITAL')"
        if ("discharge" in tl and ("medic" in tl or "tab" in tl or "advice" in tl)) and "discharge_medications" not in hints:
            hints["discharge_medications"] = f"page {p.page_number} (look for 'ADVICE ON DISCHARGE' / medication list)"
        if re.search(r"hemodynamically\s*stable|condition.{0,8}discharge|afebrile", tl) and "discharge_condition" not in hints:
            hints["discharge_condition"] = f"page {p.page_number}"
        if ("review" in tl and ("on " in tl or "in case of" in tl)) and "follow_up_instructions" not in hints:
            hints["follow_up_instructions"] = f"page {p.page_number} (look for 'Review on …' / 'Review immediately in case of …')"
        if ("awaited" in tl or "pending" in tl) and "pending_results" not in hints:
            hints["pending_results"] = f"page {p.page_number} (look for 'report awaited' / 'pending')"
        if ("allergy" in tl or "nkda" in tl or "no known drug" in tl) and "allergies" not in hints:
            hints["allergies"] = f"page {p.page_number}"
    return hints


def run_agent(
    index: DocumentIndex,
    llm: LLMClient,
    *,
    run_id: str,
    out_dir: Path,
    max_steps: int = MAX_STEPS_DEFAULT,
    correction_memory: Optional[list[str]] = None,
    flaky_mode: bool = False,
) -> RunResult:
    """Run the agent end-to-end. Returns the populated draft + trace."""
    from ..agent.schema import empty_summary

    tools = build_registry()
    state = AgentState(index=index, summary=empty_summary(), flaky_mode=flaky_mode)
    trace = Trace(run_id=run_id, out_dir=out_dir)

    system = build_system_prompt(
        tools=tools,
        doc_types_map=index.doc_types_summary(),
        correction_memory=correction_memory or [],
    )

    # Pre-pull a short preview of pages most likely to contain core facts so the
    # agent doesn't waste turns groping in the dark. These are HIGH-SIGNAL pages
    # (discharge summary / admission note); the agent must still call read_page
    # to cite, but it can plan around what's there.
    high_signal_types = ["discharge_summary", "admission_note", "medication_record"]
    previews: list[str] = []
    seen_pages: set[int] = set()
    for dt in high_signal_types:
        for cp in index.read_pages_of_type(dt, limit=4):
            if cp.page_number in seen_pages:
                continue
            seen_pages.add(cp.page_number)
            excerpt = cp.text[:1500].replace("\n", " ")
            previews.append(f"  [page {cp.page_number} — {cp.doc_type}]\n    {excerpt}")

    # Auto-detect field hints in the previews so the agent has a planning map.
    field_hints = _autodetect_field_hints(index)
    hints_block = "\n".join(f"  - {f}: {h}" for f, h in field_hints.items()) or "  (none)"

    kickoff_lines = [
        "Begin. The source PDF has been OCR'd and classified. A doc-type overview is in the system prompt.",
        "",
        "PREVIEW of high-signal pages (use these to plan; you must still call read_page + cite the exact quote):",
    ]
    kickoff_lines.extend(previews if previews else ["  (no high-signal pages auto-detected — explore via search_documents)"])
    kickoff_lines.extend([
        "",
        "AUTO-DETECTED FIELD HINTS (you must still call read_page on the cited page and verify with a verbatim quote):",
        hints_block,
        "",
        "Plan your extraction. Start by reading the lowest-numbered high-signal page and recording confirmed fields with citations. "
        "If a field is not present anywhere in the source, mark it status='missing' instead of guessing. "
        "Remember to: (a) record discharge medications via record_medication (NOT record_field), "
        "(b) reconcile_medications after recording both admission and discharge lists, "
        "(c) check_drug_interactions at least once on the discharge med list.",
    ])

    messages: list[Message] = [Message(role="system", content=system),
                               Message(role="user", content="\n".join(kickoff_lines))]

    step = 0
    terminated_reason = "max_steps_hit"
    recent_actions: list[str] = []  # for stuck-loop detection
    while step < max_steps:
        step += 1
        # --- ask LLM for next action ---
        raw = None
        parse_err = None
        for retry in range(MAX_RETRIES_PER_CALL + 1):
            try:
                raw = llm.chat(messages, response_format="json")
                action_obj = _parse_action_json(raw)
                parse_err = None
                break
            except Exception as e:  # ValueError or LLM transport
                parse_err = str(e)
                # Re-prompt with stricter instruction
                if retry < MAX_RETRIES_PER_CALL:
                    messages.append(Message(role="user",
                                            content="Your last reply was not valid JSON. "
                                                    "Reply with exactly one JSON object: "
                                                    '{"reasoning": ..., "action": ..., "args": ..., "next": ...}'))
        if parse_err:
            trace.add(TraceStep(step=step, timestamp=time.time(),
                                reasoning="(LLM returned invalid JSON after retries)",
                                action="(no-action)", args={}, result_ok=False,
                                error=f"parse_error: {parse_err}"))
            terminated_reason = "llm_parse_failure"
            break

        reasoning = str(action_obj.get("reasoning", ""))[:1000]
        action = str(action_obj.get("action", "")).strip()
        args = action_obj.get("args") or {}
        next_decision = str(action_obj.get("next", ""))[:500]
        if not isinstance(args, dict):
            args = {}

        # --- dispatch tool ---
        if action not in tools:
            res = ToolResult(ok=False, error=f"unknown tool '{action}'. Pick from: {list(tools)}")
        else:
            try:
                res = tools[action].run(state, args)
                # one auto-retry for transient (flaky) failures of read-only tools
                if (not res.ok and action in ("search_documents", "read_page", "check_drug_interactions")
                        and "transient" in (res.error or "")):
                    time.sleep(0.1)
                    res = tools[action].run(state, args)
            except Exception as e:  # final safety net
                res = ToolResult(ok=False, error=f"tool raised {type(e).__name__}: {e}")

        # --- record + observe ---
        trace.add(TraceStep(
            step=step, timestamp=time.time(), reasoning=reasoning, action=action, args=args,
            result_ok=res.ok, result_summary=_summarize_result(action, res),
            error=res.error if not res.ok else None, next_decision=next_decision,
        ))

        if action == "finalize" and res.ok:
            terminated_reason = "finalized"
            break

        # Stuck-loop detection: same (action, args) 3x in a row -> nudge to finalize.
        sig = json.dumps({"a": action, "args": args}, sort_keys=True, default=str)[:300]
        recent_actions.append(sig)
        if len(recent_actions) >= 3 and len(set(recent_actions[-3:])) == 1:
            messages.append(Message(role="assistant", content=raw if raw is not None else ""))
            messages.append(Message(role="user", content=(
                "You have called the same action with the same arguments 3 times in a row. "
                "Either choose a different action / args, mark the unresolved field as status='missing' "
                "via record_field, or call finalize. Do not repeat the same call."
            )))
            continue

        # Feed observation back
        missing, filled = _missing_filled(state.summary)
        obs = OBSERVATION_TEMPLATE.format(
            action=action,
            result=_summarize_result(action, res),
            state_summary=render_state_summary(missing, filled, state.summary.flags_for_review),
        )
        messages.append(Message(role="assistant", content=raw if raw is not None else ""))
        messages.append(Message(role="user", content=obs))

    # Always sweep for missing fields if the agent never called finalize.
    if not state.finalized:
        tools["finalize"].run(state, {})

    return RunResult(
        summary=state.summary,
        flags=list(state.summary.flags_for_review),
        trace=trace,
        finalized=state.finalized,
        step_count=step,
        terminated_reason=terminated_reason,
    )
