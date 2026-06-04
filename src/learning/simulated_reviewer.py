"""Stand-in 'doctor' that edits agent drafts with a consistent, hidden policy.

The policy is hidden from the agent — the agent only ever sees the edited
result, never the rule. This lets us manufacture (draft, edited) pairs to
train and evaluate the learning loop without real clinicians.

Editing rules (deliberately not safety-critical — they are house-style
preferences, NOT medical corrections). This matters: in Part 1 we promised the
agent never invents medicine. The reviewer here corrects style/phrasing, not
clinical facts. Optimizing toward this reward therefore reduces edit burden
without giving the agent license to fabricate.
"""
from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from typing import Callable

from ..agent.schema import DischargeSummary, MedicationItem, Sourced


# ---- Individual rules ------------------------------------------------------

_INDIAN_FREQ = {
    "1-0-0": "once daily (morning)",
    "0-1-0": "once daily (afternoon)",
    "0-0-1": "once daily (night)",
    "1-1-0": "twice daily (morning, afternoon)",
    "1-0-1": "twice daily (morning, night)",
    "0-1-1": "twice daily (afternoon, night)",
    "1-1-1": "three times daily",
}


def rule_freq_notation(s: DischargeSummary) -> DischargeSummary:
    """Normalize Indian X-Y-Z dosing notation to plain English on every med."""
    def _fix(m: MedicationItem) -> MedicationItem:
        if m.frequency and m.frequency.strip() in _INDIAN_FREQ:
            m.frequency = _INDIAN_FREQ[m.frequency.strip()]
        return m
    s.admission_medications = [_fix(copy.deepcopy(m)) for m in s.admission_medications]
    s.discharge_medications = [_fix(copy.deepcopy(m)) for m in s.discharge_medications]
    return s


def rule_diagnosis_case(s: DischargeSummary) -> DischargeSummary:
    """Reviewer prefers Title Case for diagnoses (not all-caps)."""
    def _tc(v: Sourced) -> Sourced:
        if v.status == "confirmed" and v.value and v.value.isupper():
            v.value = v.value.title()
        return v
    s.principal_diagnosis = _tc(copy.deepcopy(s.principal_diagnosis))
    s.secondary_diagnoses = [_tc(copy.deepcopy(d)) for d in s.secondary_diagnoses]
    return s


def rule_discharge_condition(s: DischargeSummary) -> DischargeSummary:
    """Reviewer rephrases 'Hemodynamically stable' -> 'Stable; afebrile at discharge'."""
    v = s.discharge_condition
    if v.status == "confirmed" and v.value and re.search(r"hemodynamically\s+stable", v.value, re.I):
        v = copy.deepcopy(v)
        v.value = "Stable; afebrile at discharge."
        s.discharge_condition = v
    return s


def rule_followup_red_flags(s: DischargeSummary) -> DischargeSummary:
    """Reviewer always appends a red-flag counseling line to follow-up."""
    v = s.follow_up_instructions
    if v.status == "confirmed" and v.value:
        addendum = "Patient and family counselled on red-flag symptoms (high fever, persistent vomiting, decreased urine output) and advised immediate review."
        if "red-flag" not in v.value.lower():
            v = copy.deepcopy(v)
            v.value = v.value.rstrip(". ") + ". " + addendum
            s.follow_up_instructions = v
    return s


def rule_hospital_course_brevity(s: DischargeSummary) -> DischargeSummary:
    """Trim to a max sentence count of 4."""
    v = s.hospital_course
    if v.status == "confirmed" and v.value:
        sentences = re.split(r"(?<=[.!?])\s+", v.value.strip())
        if len(sentences) > 4:
            v = copy.deepcopy(v)
            v.value = " ".join(sentences[:4])
            s.hospital_course = v
    return s


REVIEWER_RULES: list[Callable[[DischargeSummary], DischargeSummary]] = [
    rule_freq_notation,
    rule_diagnosis_case,
    rule_discharge_condition,
    rule_followup_red_flags,
    rule_hospital_course_brevity,
]


# ---- Reviewer interface ----------------------------------------------------

@dataclass
class ReviewResult:
    original: DischargeSummary
    edited: DischargeSummary
    rules_fired: list[str]


def review(draft: DischargeSummary) -> ReviewResult:
    edited = copy.deepcopy(draft)
    fired = []
    for rule in REVIEWER_RULES:
        before = edited.model_dump_json()
        edited = rule(edited)
        if edited.model_dump_json() != before:
            fired.append(rule.__name__)
    return ReviewResult(original=draft, edited=edited, rules_fired=fired)
