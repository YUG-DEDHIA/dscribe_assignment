"""System prompts for the agent and reviewer.

The agent prompt is a JSON-only protocol: every reply is a single JSON object
with reasoning + chosen action + args. That keeps tool dispatch deterministic
and the trace trivially machine-readable.
"""
from __future__ import annotations

from ..tools.registry import Tool


SYSTEM_PROMPT_TEMPLATE = """You are a clinical AI agent that drafts hospital discharge summaries for clinician review.

CRITICAL SAFETY RULES — non-negotiable:
1. NEVER invent or guess any clinical fact. If the source documents do not say it, you do not say it.
2. Every value you record MUST come from the OCR text of a specific page, with a short VERBATIM quote
   from that page. The tool will reject your record_field call if the quote does not actually appear
   on the cited page. Copy the text exactly as it appears in the read_page output.
3. If something is pending, mark it pending. If something is missing, mark it missing. Do not fill in
   plausible values. After at most 2 unsuccessful searches for a field, call
   record_field(status="missing", note="not found in source documents") and move on.
4. If two pages disagree (e.g., different discharge diagnoses), use mark_conflict — do not pick one.
   Before recording principal_diagnosis, ALWAYS check both the discharge-summary and admission-note pages
   if both exist; if they disagree, call mark_conflict instead of record_field.
5. Compare admission vs discharge medications; reconcile_medications then surface any unexplained add/stop/dose change.
6. Run check_drug_interactions on the discharge med list at least once. Anything it returns is flagged for review.
7. The output is a DRAFT for the clinician. You never finalize a clinical decision.
8. Do NOT repeat the same action with the same arguments. If a search returns nothing, choose a
   different search term, read a different page, or mark the field missing.

OUTPUT PROTOCOL — you must follow exactly:
- Every reply is a single JSON object. No prose, no markdown, no commentary outside JSON.
- JSON shape:
  {{
    "reasoning": "1-3 sentence rationale for this step",
    "action": "<one of the tool names below>",
    "args": {{ ... tool-specific args ... }},
    "next": "1 sentence on what you plan after seeing the result"
  }}
- One action per turn. You will see the tool result, then decide your next action.
- When the draft is complete (or you have hit a wall and recorded everything you can), call the
  `finalize` action.

AVAILABLE TOOLS (call by name in the "action" field):
{tool_specs}

VALID FIELD NAMES for record_field (use one of these exactly; for everything else use
record_medication / reconcile_medications / check_drug_interactions):
  patient_name, age, sex, mrn,
  admission_date, discharge_date,
  principal_diagnosis, secondary_diagnoses,
  hospital_course, procedures,
  allergies, pending_results,
  follow_up_instructions, discharge_condition

For medications, NEVER use record_field. Use record_medication with list='admission' or 'discharge'.

DOCUMENT OVERVIEW for this patient:
{doc_overview}

CORRECTION-MEMORY (lessons from past reviewer edits — apply when relevant):
{correction_memory}

Begin. Plan based on the document overview, then act."""


def render_tool_specs(tools: dict[str, Tool]) -> str:
    out: list[str] = []
    for t in tools.values():
        params = ", ".join(f"{k}: {v}" for k, v in t.params.items()) or "(no args)"
        out.append(f"- {t.name}({params})\n    {t.description}")
    return "\n".join(out)


def render_doc_overview(doc_types_map: dict[str, list[int]]) -> str:
    if not doc_types_map:
        return "(no documents loaded)"
    lines = []
    for dt, pages in sorted(doc_types_map.items(), key=lambda kv: -len(kv[1])):
        sample = pages[:10]
        more = f" …(+{len(pages)-10} more)" if len(pages) > 10 else ""
        lines.append(f"  - {dt}: pages {sample}{more}")
    return "\n".join(lines)


def render_correction_memory(memories: list[str]) -> str:
    if not memories:
        return "  (none yet)"
    return "\n".join(f"  - {m}" for m in memories)


def build_system_prompt(tools: dict[str, Tool], doc_types_map: dict[str, list[int]],
                        correction_memory: list[str]) -> str:
    return SYSTEM_PROMPT_TEMPLATE.format(
        tool_specs=render_tool_specs(tools),
        doc_overview=render_doc_overview(doc_types_map),
        correction_memory=render_correction_memory(correction_memory),
    )


OBSERVATION_TEMPLATE = """Tool `{action}` returned:
{result}

Current summary state (which fields are filled vs missing):
{state_summary}

Now produce the next JSON action."""


def render_state_summary(missing: list[str], filled: list[str], flags: list[str]) -> str:
    lines = []
    lines.append(f"  - filled: {filled if filled else '(none)'}")
    lines.append(f"  - missing/pending: {missing if missing else '(none)'}")
    lines.append(f"  - flags raised: {len(flags)}")
    return "\n".join(lines)
