"""Tool registry the agent dispatches against.

Each tool:
- Has a name, description, and JSON-schema-ish param spec (used in the prompt).
- Has a Python `run(state, args) -> ToolResult` implementation.
- Can fail; failures are returned as ToolResult(ok=False, ...) so the loop can
  retry / fall back / report rather than crash.

Tools are intentionally small. The interesting decisions — *which* tool to call
and *when* — are the agent's job.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import Levenshtein

from ..agent.schema import (
    Citation,
    DischargeSummary,
    MedicationChange,
    MedicationItem,
    Sourced,
)
from ..ingest.index import DocumentIndex


# ---- Mutable state passed through every tool ------------------------------

@dataclass
class AgentState:
    index: DocumentIndex
    summary: DischargeSummary
    # Counters/flags
    drug_interaction_checked: bool = False
    flags: list[str] = field(default_factory=list)
    # Tool-failure controls for testing robustness
    flaky_mode: bool = False  # if True, tools intermittently fail
    finalized: bool = False


@dataclass
class ToolResult:
    ok: bool
    data: Any = None
    error: Optional[str] = None


@dataclass
class Tool:
    name: str
    description: str
    params: dict[str, str]      # name -> human description (used to render prompt schema)
    run: Callable[[AgentState, dict], ToolResult]


# ---- Section / field name maps --------------------------------------------

_FIELD_SETTERS: dict[str, Callable[[DischargeSummary, Sourced], None]] = {
    "patient_name": lambda s, v: setattr(s, "patient_name", v),
    "age": lambda s, v: setattr(s, "age", v),
    "sex": lambda s, v: setattr(s, "sex", v),
    "mrn": lambda s, v: setattr(s, "mrn", v),
    "admission_date": lambda s, v: setattr(s, "admission_date", v),
    "discharge_date": lambda s, v: setattr(s, "discharge_date", v),
    "principal_diagnosis": lambda s, v: setattr(s, "principal_diagnosis", v),
    "hospital_course": lambda s, v: setattr(s, "hospital_course", v),
    "allergies": lambda s, v: setattr(s, "allergies", v),
    "follow_up_instructions": lambda s, v: setattr(s, "follow_up_instructions", v),
    "discharge_condition": lambda s, v: setattr(s, "discharge_condition", v),
}


_LIST_APPENDERS: dict[str, Callable[[DischargeSummary, Sourced], None]] = {
    "secondary_diagnoses": lambda s, v: s.secondary_diagnoses.append(v),
    "procedures": lambda s, v: s.procedures.append(v),
    "pending_results": lambda s, v: s.pending_results.append(v),
}


# ---- Tool implementations -------------------------------------------------

def _maybe_fail(state: AgentState, prob: float = 0.15) -> Optional[str]:
    if state.flaky_mode and random.random() < prob:
        return "transient tool failure (simulated)"
    return None


def _normalize(s: str) -> str:
    return "".join(ch.lower() for ch in s if ch.isalnum())


def _quote_appears_on_page(state: AgentState, page: int, quote: str,
                           min_similarity: float = 0.85) -> tuple[bool, Optional[str]]:
    """Verify that the cited quote appears (near-verbatim) on the cited page.

    Strategy: normalize both to alnum-lowercase. First try exact substring match.
    If that fails, slide a window the size of the quote across the page text and
    compute Levenshtein-ratio similarity; accept if any window is >= min_similarity.
    This tolerates small OCR/transcription typos without granting license to
    fabricate.
    """
    p = state.index.read_page(page)
    if not p:
        return False, f"page {page} does not exist"
    q_norm = _normalize(quote)
    if not q_norm:
        return False, "quote is empty after normalization"
    if len(q_norm) < 4:
        return False, f"quote {quote!r} is too short to verify; cite a longer verbatim snippet"
    page_norm = _normalize(p.text)
    if q_norm in page_norm:
        return True, None
    # Sliding-window fuzzy compare. Step the window in coarse jumps for speed.
    L = len(q_norm)
    if L <= len(page_norm):
        step = max(1, L // 8)
        for start in range(0, len(page_norm) - L + 1, step):
            window = page_norm[start:start + L]
            sim = Levenshtein.ratio(q_norm, window)
            if sim >= min_similarity:
                return True, None
        # Allow shorter quotes to anchor: try the first 80% of the quote vs page.
        anchor = q_norm[: max(8, int(0.8 * L))]
        for start in range(0, len(page_norm) - len(anchor) + 1, max(1, len(anchor) // 8)):
            window = page_norm[start:start + len(anchor)]
            if Levenshtein.ratio(anchor, window) >= min_similarity:
                return True, None
    return False, (f"quote {quote!r} not found on page {page} (OCR text). "
                   "Copy a verbatim snippet from the read_page output.")


# Fields where the recorded value MUST be derivable from the cited quote.
# (Skipped for long-form fields where the value may be a paraphrase.)
_SHORT_FIELDS = {
    "patient_name", "age", "sex", "mrn", "admission_date", "discharge_date",
    "principal_diagnosis", "allergies", "discharge_condition",
    "secondary_diagnoses", "procedures", "pending_results",
}


def _value_supported_by_quote(value: str, quote: str) -> tuple[bool, Optional[str]]:
    """For short fields, the value's normalized form must be a substring of the quote."""
    v_norm = _normalize(value)
    q_norm = _normalize(quote)
    if not v_norm:
        return False, "value is empty"
    # Accept if value is contained in quote OR quote is contained in value
    # (LLMs sometimes shorten/clean up the OCR text in the value).
    if v_norm in q_norm or q_norm in v_norm:
        return True, None
    # Light fuzz: allow if 80% of value chars appear contiguously somewhere in quote.
    if len(v_norm) >= 6:
        chunk = v_norm[: max(6, int(0.8 * len(v_norm)))]
        if chunk in q_norm:
            return True, None
    return False, (f"value {value!r} is not supported by quote {quote!r}. "
                   "The quote you cite must contain the value you record, or you must "
                   "mark this field missing instead of fabricating it.")


def _search_documents(state: AgentState, args: dict) -> ToolResult:
    err = _maybe_fail(state)
    if err:
        return ToolResult(ok=False, error=err)
    query = args.get("query", "").strip()
    doc_type = args.get("doc_type")
    if not query:
        return ToolResult(ok=False, error="missing 'query' arg")
    hits = state.index.search(query, top_k=args.get("top_k", 6), doc_type=doc_type)
    return ToolResult(ok=True, data=[
        {"page": h.page_number, "doc_type": h.doc_type, "snippet": h.snippet,
         "score": round(h.score, 2)}
        for h in hits
    ])


def _read_page(state: AgentState, args: dict) -> ToolResult:
    err = _maybe_fail(state)
    if err:
        return ToolResult(ok=False, error=err)
    page = args.get("page")
    if not isinstance(page, int):
        try:
            page = int(page)
        except (TypeError, ValueError):
            return ToolResult(ok=False, error="missing or invalid 'page' arg")
    p = state.index.read_page(page)
    if not p:
        return ToolResult(ok=False, error=f"page {page} not found")
    text = p.text
    # Trim very long pages to keep prompt small
    if len(text) > 4000:
        text = text[:4000] + "\n…(truncated)"
    return ToolResult(ok=True, data={"page": page, "doc_type": p.doc_type, "text": text})


def _list_doc_types(state: AgentState, args: dict) -> ToolResult:
    return ToolResult(ok=True, data=state.index.doc_types_summary())


def _record_field(state: AgentState, args: dict) -> ToolResult:
    field_name = args.get("field")
    value = args.get("value")
    page = args.get("page")
    quote = args.get("quote", "")
    status = args.get("status", "confirmed")

    if not field_name:
        return ToolResult(ok=False, error="missing 'field'")
    if status == "confirmed":
        if value in (None, ""):
            return ToolResult(ok=False, error="confirmed value cannot be empty")
        if page is None or not quote:
            # GUARDRAIL: confirmed facts require a citation
            return ToolResult(
                ok=False,
                error="confirmed values require a citation (page + verbatim quote)",
            )
        ok, why = _quote_appears_on_page(state, int(page), quote)
        if not ok:
            return ToolResult(
                ok=False,
                error=f"citation check failed: {why} If the field is not found in any page, "
                      "use status='missing' instead of fabricating a citation.",
            )
        if field_name in _SHORT_FIELDS:
            ok, why = _value_supported_by_quote(str(value), quote)
            if not ok:
                return ToolResult(ok=False, error=f"value/quote mismatch: {why}")

    citation: Optional[Citation] = None
    if page is not None:
        try:
            citation = Citation(page=int(page), quote=quote or "")
        except Exception as e:
            return ToolResult(ok=False, error=f"invalid citation: {e}")

    sourced = Sourced(value=str(value or ""), citation=citation, status=status,
                      note=args.get("note"))
    if field_name in _FIELD_SETTERS:
        _FIELD_SETTERS[field_name](state.summary, sourced)
    elif field_name in _LIST_APPENDERS:
        _LIST_APPENDERS[field_name](state.summary, sourced)
    else:
        return ToolResult(ok=False, error=f"unknown field '{field_name}'")
    return ToolResult(ok=True, data={"field": field_name, "status": status})


def _record_medication(state: AgentState, args: dict) -> ToolResult:
    list_name = args.get("list")  # "admission" or "discharge"
    if list_name not in ("admission", "discharge"):
        return ToolResult(ok=False, error="'list' must be 'admission' or 'discharge'")
    name = (args.get("name") or "").strip()
    if not name:
        return ToolResult(ok=False, error="medication 'name' required")
    page = args.get("page")
    quote = args.get("quote", "")
    if page is None or not quote:
        return ToolResult(ok=False, error="medication requires a citation: page + verbatim quote")
    ok, why = _quote_appears_on_page(state, int(page), quote)
    if not ok:
        return ToolResult(
            ok=False,
            error=f"citation check failed for medication {name!r}: {why}",
        )
    # Med name (or at least its first 5 chars) should appear in the quote.
    ok2, why2 = _value_supported_by_quote(name, quote)
    if not ok2:
        return ToolResult(ok=False, error=f"med name/quote mismatch: {why2}")
    citation = Citation(page=int(page), quote=quote)
    item = MedicationItem(
        name=name,
        dose=args.get("dose"),
        frequency=args.get("frequency"),
        duration=args.get("duration"),
        route=args.get("route"),
        indication=args.get("indication"),
        citation=citation,
    )
    target = (state.summary.admission_medications
              if list_name == "admission" else state.summary.discharge_medications)
    target.append(item)
    return ToolResult(ok=True, data={"recorded": name, "list": list_name})


def _reconcile_medications(state: AgentState, args: dict) -> ToolResult:
    """Compare admission vs discharge meds and surface differences."""
    admit = {m.name.lower(): m for m in state.summary.admission_medications}
    disch = {m.name.lower(): m for m in state.summary.discharge_medications}
    state.summary.medication_changes = []  # rebuild
    seen = set()
    for name, dm in disch.items():
        seen.add(name)
        am = admit.get(name)
        if am is None:
            state.summary.medication_changes.append(MedicationChange(
                change_type="added",
                medication=dm.name,
                detail=f"{dm.dose or ''} {dm.frequency or ''}".strip(),
                reason_documented=False,
                citation=dm.citation,
                requires_reconciliation=True,
                reconciliation_note="New medication on discharge with no documented reason — verify intent.",
            ))
        elif (am.dose or "") != (dm.dose or ""):
            state.summary.medication_changes.append(MedicationChange(
                change_type="dose_changed",
                medication=dm.name,
                detail=f"{am.dose} -> {dm.dose}",
                reason_documented=False,
                citation=dm.citation,
                requires_reconciliation=True,
            ))
        elif (am.frequency or "") != (dm.frequency or ""):
            state.summary.medication_changes.append(MedicationChange(
                change_type="frequency_changed",
                medication=dm.name,
                detail=f"{am.frequency} -> {dm.frequency}",
                reason_documented=False,
                citation=dm.citation,
                requires_reconciliation=True,
            ))
        else:
            state.summary.medication_changes.append(MedicationChange(
                change_type="unchanged",
                medication=dm.name,
                citation=dm.citation,
            ))
    for name, am in admit.items():
        if name not in seen:
            state.summary.medication_changes.append(MedicationChange(
                change_type="stopped",
                medication=am.name,
                detail=f"{am.dose or ''} {am.frequency or ''}".strip(),
                reason_documented=False,
                citation=am.citation,
                requires_reconciliation=True,
                reconciliation_note="Was on this drug at admission; not on discharge list — confirm intent.",
            ))
    return ToolResult(ok=True, data={"changes": len(state.summary.medication_changes)})


def _check_drug_interactions(state: AgentState, args: dict) -> ToolResult:
    """Mock external drug-interaction lookup. Deterministic by drug-pair name."""
    err = _maybe_fail(state, prob=0.1)
    if err:
        return ToolResult(ok=False, error=err)
    drugs = args.get("drugs")
    if not isinstance(drugs, list) or not drugs:
        # Fall back to current discharge med list
        drugs = [m.name for m in state.summary.discharge_medications]
    drugs = [d.upper().strip() for d in drugs if d]

    # Toy interaction table — illustrative, not a clinical source of truth
    known = {
        frozenset({"WARFARIN", "ASPIRIN"}): "Major: increased bleeding risk.",
        frozenset({"WARFARIN", "CIPROFLOXACIN"}): "Major: ciprofloxacin can potentiate warfarin (INR rise).",
        frozenset({"CLOPIDOGREL", "OMEPRAZOLE"}): "Moderate: PPI may reduce clopidogrel efficacy; prefer pantoprazole.",
        frozenset({"AMIODARONE", "WARFARIN"}): "Major: amiodarone increases warfarin effect.",
        frozenset({"METFORMIN", "CONTRAST"}): "Hold metformin around iodinated contrast (AKI risk).",
        frozenset({"SSRI", "TRAMADOL"}): "Serotonin syndrome risk.",
    }
    findings: list[str] = []
    for i in range(len(drugs)):
        for j in range(i + 1, len(drugs)):
            pair = frozenset({drugs[i], drugs[j]})
            if pair in known:
                findings.append(f"{drugs[i]} + {drugs[j]}: {known[pair]}")
    state.drug_interaction_checked = True
    state.summary.drug_interactions_checked = True
    state.summary.drug_interaction_findings = findings
    if findings:
        for f in findings:
            state.flags.append(f"Drug interaction: {f}")
            state.summary.flags_for_review.append(f"Drug interaction: {f}")
    return ToolResult(ok=True, data={"checked": drugs, "findings": findings})


def _flag_for_clinician(state: AgentState, args: dict) -> ToolResult:
    msg = args.get("message") or args.get("reason")
    if not msg:
        return ToolResult(ok=False, error="missing 'message'")
    state.flags.append(msg)
    state.summary.flags_for_review.append(msg)
    return ToolResult(ok=True, data={"flagged": msg})


def _mark_conflict(state: AgentState, args: dict) -> ToolResult:
    field_name = args.get("field")
    options = args.get("options", [])  # list of {value, page, quote}
    if not field_name or not options:
        return ToolResult(ok=False, error="need 'field' and non-empty 'options'")
    note = "Sources disagree: " + " | ".join(
        f"p.{o.get('page')}: {o.get('value')}" for o in options
    )
    sourced = Sourced(
        value=options[0].get("value", ""),
        citation=Citation(page=int(options[0].get("page", 0)),
                          quote=options[0].get("quote", "")),
        status="conflict",
        note=note,
    )
    if field_name in _FIELD_SETTERS:
        _FIELD_SETTERS[field_name](state.summary, sourced)
        state.summary.flags_for_review.append(f"Conflict in {field_name}: {note}")
        return ToolResult(ok=True, data={"field": field_name})
    return ToolResult(ok=False, error=f"cannot mark conflict on field '{field_name}'")


def _finalize(state: AgentState, args: dict) -> ToolResult:
    state.finalized = True
    # Sweep: any still-missing required field gets flagged.
    required = ["patient_name", "age", "sex", "mrn", "admission_date", "discharge_date",
                "principal_diagnosis", "hospital_course", "allergies",
                "follow_up_instructions", "discharge_condition"]
    missing = []
    for r in required:
        s: Sourced = getattr(state.summary, r)
        if s.status == "missing" or not s.value:
            missing.append(r)
    for r in missing:
        state.summary.flags_for_review.append(f"Required field '{r}' is missing — clinician must supply.")
    return ToolResult(ok=True, data={"missing_required": missing})


# ---- Registry assembly -----------------------------------------------------

def build_registry() -> dict[str, Tool]:
    tools = [
        Tool(
            name="list_doc_types",
            description="Return a map of document type -> page numbers in the source PDF. Use first to plan.",
            params={},
            run=_list_doc_types,
        ),
        Tool(
            name="search_documents",
            description="Keyword search across all OCRed pages; returns top page hits with snippets.",
            params={"query": "search query (required)",
                    "doc_type": "optional doc-type filter",
                    "top_k": "optional, default 6"},
            run=_search_documents,
        ),
        Tool(
            name="read_page",
            description="Read the full OCR text of one page. Use after search_documents to verify a snippet.",
            params={"page": "1-indexed page number (required)"},
            run=_read_page,
        ),
        Tool(
            name="record_field",
            description=("Record a value for one discharge-summary field. Confirmed values REQUIRE "
                         "page + quote citation. Use status='missing' or 'pending' when not found."),
            params={
                "field": "field name (patient_name, age, sex, mrn, admission_date, discharge_date, "
                          "principal_diagnosis, secondary_diagnoses, hospital_course, procedures, "
                          "allergies, pending_results, follow_up_instructions, discharge_condition)",
                "value": "string value",
                "page": "citation page (int) — required if status=confirmed",
                "quote": "short verbatim quote from OCR — required if status=confirmed",
                "status": "'confirmed' | 'missing' | 'pending' | 'conflict' | 'flag'",
                "note": "optional human note",
            },
            run=_record_field,
        ),
        Tool(
            name="record_medication",
            description="Add a medication item to the admission or discharge list.",
            params={"list": "'admission' or 'discharge'",
                    "name": "medication name (required)",
                    "dose": "e.g. '40 mg'",
                    "frequency": "e.g. '1-0-0'",
                    "duration": "e.g. '7 DAYS'",
                    "route": "PO/IV/IM",
                    "indication": "why prescribed",
                    "page": "citation page (required)",
                    "quote": "verbatim quote"},
            run=_record_medication,
        ),
        Tool(
            name="reconcile_medications",
            description="Compare admission vs discharge medication lists; populate medication_changes "
                        "and flag undocumented adds/stops/dose-changes for clinician review.",
            params={},
            run=_reconcile_medications,
        ),
        Tool(
            name="check_drug_interactions",
            description="Look up pairwise interactions among the discharge medication list. "
                        "Mock external service. Any finding is auto-flagged for clinician review.",
            params={"drugs": "optional list[str] — defaults to current discharge meds"},
            run=_check_drug_interactions,
        ),
        Tool(
            name="mark_conflict",
            description="Use when two source pages disagree on a field's value. Records the conflict "
                        "instead of arbitrarily picking one.",
            params={"field": "discharge-summary field name",
                    "options": "list of {value, page, quote}"},
            run=_mark_conflict,
        ),
        Tool(
            name="flag_for_clinician",
            description="Escalate a free-form concern for clinician review (safety signal, ambiguity, etc.).",
            params={"message": "the concern (required)"},
            run=_flag_for_clinician,
        ),
        Tool(
            name="finalize",
            description="Mark the draft complete. Any required field still missing will be flagged.",
            params={},
            run=_finalize,
        ),
    ]
    return {t.name: t for t in tools}
