"""Reward = inverse of editor's normalized edit distance, per section.

We score each section independently, then average. Higher reward = less editing
needed = closer to the reviewer's preferred output.
"""
from __future__ import annotations

from dataclasses import dataclass

import Levenshtein

from ..agent.schema import DischargeSummary


def _flatten_section(name: str, draft: DischargeSummary) -> str:
    """Render one section as a single string for diffing."""
    if name == "demographics":
        s = draft
        return " | ".join([s.patient_name.value, s.age.value, s.sex.value, s.mrn.value])
    if name == "encounter":
        return " | ".join([draft.admission_date.value, draft.discharge_date.value])
    if name == "diagnoses":
        secs = " ; ".join(d.value for d in draft.secondary_diagnoses)
        return f"{draft.principal_diagnosis.value} || {secs}"
    if name == "hospital_course":
        return draft.hospital_course.value
    if name == "allergies":
        return draft.allergies.value
    if name == "admission_medications":
        return "\n".join(f"{m.name} {m.dose or ''} {m.frequency or ''}".strip()
                         for m in draft.admission_medications)
    if name == "discharge_medications":
        return "\n".join(f"{m.name} {m.dose or ''} {m.frequency or ''}".strip()
                         for m in draft.discharge_medications)
    if name == "discharge_condition":
        return draft.discharge_condition.value
    if name == "follow_up":
        return draft.follow_up_instructions.value
    return ""


SECTIONS = [
    "demographics", "encounter", "diagnoses", "hospital_course", "allergies",
    "admission_medications", "discharge_medications",
    "discharge_condition", "follow_up",
]


def normalized_edit_distance(a: str, b: str) -> float:
    if not a and not b:
        return 0.0
    dist = Levenshtein.distance(a, b)
    return dist / max(len(a), len(b), 1)


@dataclass
class ScoreBreakdown:
    by_section: dict[str, float]
    avg_distance: float           # over ALL sections (treats empty-vs-empty as 0)
    reward: float
    # Honest extraction-aware metrics:
    filled_sections: list[str]    # sections where draft OR edited had content
    avg_distance_filled: float    # avg edit distance over filled sections only
    extraction_coverage: float    # fraction of sections the agent populated


def score(draft: DischargeSummary, edited: DischargeSummary) -> ScoreBreakdown:
    by_section: dict[str, float] = {}
    filled: list[str] = []
    draft_filled: list[str] = []
    for sec in SECTIONS:
        a = _flatten_section(sec, draft)
        b = _flatten_section(sec, edited)
        by_section[sec] = normalized_edit_distance(a, b)
        if a.strip() or b.strip():
            filled.append(sec)
        if a.strip():
            draft_filled.append(sec)
    avg = sum(by_section.values()) / len(by_section)
    avg_f = (
        sum(by_section[s] for s in filled) / len(filled) if filled else 0.0
    )
    coverage = len(draft_filled) / len(SECTIONS)
    return ScoreBreakdown(
        by_section=by_section, avg_distance=avg, reward=1.0 - avg_f,
        filled_sections=filled, avg_distance_filled=avg_f,
        extraction_coverage=coverage,
    )
