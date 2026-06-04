"""Discharge summary output schema.

Every field is structured so we can (a) measure section-level edit distance
against a simulated reviewer's corrected version (Part 2), and (b) enforce that
every value carries a source citation (Part 1 no-fabrication guardrail).
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


# ---- Citation --------------------------------------------------------------

class Citation(BaseModel):
    """Where in the source PDF a fact came from."""
    page: int = Field(..., description="1-indexed page of the source PDF")
    quote: str = Field(..., description="Short verbatim snippet from OCR text that supports the value")


class Sourced(BaseModel):
    """A value with a citation. Used for any single clinical fact."""
    value: str
    citation: Optional[Citation] = None
    status: Literal["confirmed", "missing", "pending", "conflict", "flag"] = "confirmed"
    note: Optional[str] = None  # Why missing/pending/conflict/flagged


# ---- Medications -----------------------------------------------------------

class MedicationItem(BaseModel):
    name: str
    dose: Optional[str] = None
    frequency: Optional[str] = None
    duration: Optional[str] = None
    route: Optional[str] = None
    indication: Optional[str] = None
    citation: Optional[Citation] = None


class MedicationChange(BaseModel):
    change_type: Literal["added", "stopped", "dose_changed", "frequency_changed", "unchanged"]
    medication: str
    detail: Optional[str] = None
    reason_documented: bool = False
    citation: Optional[Citation] = None
    requires_reconciliation: bool = False
    reconciliation_note: Optional[str] = None


# ---- Top-level summary -----------------------------------------------------

class DischargeSummary(BaseModel):
    # Demographics
    patient_name: Sourced
    age: Sourced
    sex: Sourced
    mrn: Sourced

    # Encounter
    admission_date: Sourced
    discharge_date: Sourced

    # Diagnoses
    principal_diagnosis: Sourced
    secondary_diagnoses: list[Sourced] = Field(default_factory=list)

    # Course
    hospital_course: Sourced  # multi-line text
    procedures: list[Sourced] = Field(default_factory=list)

    # Medications
    admission_medications: list[MedicationItem] = Field(default_factory=list)
    discharge_medications: list[MedicationItem] = Field(default_factory=list)
    medication_changes: list[MedicationChange] = Field(default_factory=list)

    # Safety
    allergies: Sourced
    drug_interactions_checked: bool = False
    drug_interaction_findings: list[str] = Field(default_factory=list)

    # Pending / follow-up
    pending_results: list[Sourced] = Field(default_factory=list)
    follow_up_instructions: Sourced
    discharge_condition: Sourced

    # Clinician-review flags raised by the agent
    flags_for_review: list[str] = Field(default_factory=list)

    def to_markdown(self) -> str:
        return _render_markdown(self)


def _src(s: Sourced) -> str:
    if s.status == "missing":
        return f"_[MISSING — {s.note or 'not found in source documents'}]_"
    if s.status == "pending":
        return f"_[PENDING — {s.value or s.note or 'result not yet available'}]_"
    if s.status == "conflict":
        return f"_[CONFLICT — {s.note or 'sources disagree'}]_ (one value: {s.value})"
    if s.status == "flag":
        return f"**[FLAG]** {s.value} — _{s.note or 'flagged for clinician review'}_"
    return s.value


def _cite(c: Optional[Citation]) -> str:
    if not c:
        return ""
    return f" _(p.{c.page})_"


def _render_markdown(s: DischargeSummary) -> str:
    lines: list[str] = []
    lines.append("# Discharge Summary — DRAFT FOR CLINICIAN REVIEW")
    lines.append("")
    lines.append("> ⚠️  This is an auto-generated draft. Every field must be reviewed before finalizing.")
    lines.append("")

    lines.append("## Patient Demographics")
    lines.append(f"- **Name:** {_src(s.patient_name)}{_cite(s.patient_name.citation)}")
    lines.append(f"- **Age:** {_src(s.age)}{_cite(s.age.citation)}")
    lines.append(f"- **Sex:** {_src(s.sex)}{_cite(s.sex.citation)}")
    lines.append(f"- **MRN:** {_src(s.mrn)}{_cite(s.mrn.citation)}")
    lines.append("")

    lines.append("## Encounter")
    lines.append(f"- **Admission:** {_src(s.admission_date)}{_cite(s.admission_date.citation)}")
    lines.append(f"- **Discharge:** {_src(s.discharge_date)}{_cite(s.discharge_date.citation)}")
    lines.append("")

    lines.append("## Diagnoses")
    lines.append(f"- **Principal:** {_src(s.principal_diagnosis)}{_cite(s.principal_diagnosis.citation)}")
    if s.secondary_diagnoses:
        lines.append("- **Secondary:**")
        for d in s.secondary_diagnoses:
            lines.append(f"  - {_src(d)}{_cite(d.citation)}")
    else:
        lines.append("- **Secondary:** _none recorded_")
    lines.append("")

    lines.append("## Hospital Course")
    lines.append(_src(s.hospital_course))
    lines.append(_cite(s.hospital_course.citation))
    lines.append("")

    lines.append("## Procedures")
    if s.procedures:
        for p in s.procedures:
            lines.append(f"- {_src(p)}{_cite(p.citation)}")
    else:
        lines.append("_none recorded_")
    lines.append("")

    lines.append("## Allergies")
    lines.append(f"{_src(s.allergies)}{_cite(s.allergies.citation)}")
    lines.append("")

    lines.append("## Medications — Admission")
    if s.admission_medications:
        for m in s.admission_medications:
            cite = f" _(p.{m.citation.page})_" if m.citation else ""
            lines.append(f"- {m.name} {m.dose or ''} {m.frequency or ''} {m.duration or ''}{cite}".strip())
    else:
        lines.append("_no admission medication list found_")
    lines.append("")

    lines.append("## Medications — Discharge")
    if s.discharge_medications:
        for m in s.discharge_medications:
            cite = f" _(p.{m.citation.page})_" if m.citation else ""
            lines.append(f"- {m.name} {m.dose or ''} {m.frequency or ''} {m.duration or ''}{cite}".strip())
    else:
        lines.append("_no discharge medication list found_")
    lines.append("")

    lines.append("## Medication Reconciliation")
    if s.medication_changes:
        for c in s.medication_changes:
            tag = c.change_type.upper().replace("_", " ")
            recon = " **— RECONCILIATION REQUIRED**" if c.requires_reconciliation else ""
            reason = "" if c.reason_documented else " _(no reason documented)_"
            cite = f" _(p.{c.citation.page})_" if c.citation else ""
            extra = f" — {c.reconciliation_note}" if c.reconciliation_note else ""
            lines.append(f"- **{tag}**: {c.medication} {c.detail or ''}{reason}{recon}{cite}{extra}")
    else:
        lines.append("_no medication changes identified_")
    lines.append("")

    lines.append("## Drug Interaction Check")
    if s.drug_interactions_checked:
        if s.drug_interaction_findings:
            for f in s.drug_interaction_findings:
                lines.append(f"- ⚠️ {f}")
        else:
            lines.append("- No interactions flagged by lookup tool.")
    else:
        lines.append("- _Not performed._")
    lines.append("")

    lines.append("## Pending Results")
    if s.pending_results:
        for p in s.pending_results:
            lines.append(f"- {_src(p)}{_cite(p.citation)}")
    else:
        lines.append("_none recorded_")
    lines.append("")

    lines.append("## Follow-up Instructions")
    lines.append(f"{_src(s.follow_up_instructions)}{_cite(s.follow_up_instructions.citation)}")
    lines.append("")

    lines.append("## Discharge Condition")
    lines.append(f"{_src(s.discharge_condition)}{_cite(s.discharge_condition.citation)}")
    lines.append("")

    if s.flags_for_review:
        lines.append("## ⚠️ Flags For Clinician Review")
        for f in s.flags_for_review:
            lines.append(f"- {f}")
        lines.append("")

    return "\n".join(lines)


def empty_summary() -> DischargeSummary:
    """Start an empty summary with every field marked missing.

    The agent fills fields by calling record_field. Any field still missing at
    finalize time stays missing — this is the no-fabrication guardrail.
    """
    m = lambda: Sourced(value="", status="missing", note="not yet sourced")  # noqa: E731
    return DischargeSummary(
        patient_name=m(),
        age=m(),
        sex=m(),
        mrn=m(),
        admission_date=m(),
        discharge_date=m(),
        principal_diagnosis=m(),
        secondary_diagnoses=[],
        hospital_course=m(),
        procedures=[],
        admission_medications=[],
        discharge_medications=[],
        medication_changes=[],
        allergies=m(),
        pending_results=[],
        follow_up_instructions=m(),
        discharge_condition=m(),
    )
