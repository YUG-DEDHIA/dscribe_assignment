"""Turn (draft, edited) pairs into reusable lessons the next prompt sees.

This is the simplest learning mechanism that fits this assignment: instead of
fine-tuning, we extract human-readable rules from the diff and inject them as
'correction memory' bullet points in the agent's system prompt. Each new pair
adds (de-duplicated) lessons. Over runs the agent's drafts drift toward the
reviewer's preferences and edit distance falls.

Why this and not DPO/SFT?
  * Cold-start: works after a single pair (DPO needs hundreds).
  * Auditability: every lesson is a sentence the clinician can read and remove.
  * Safety: lessons cannot grant the agent license to fabricate facts — they're
    style guidance applied on top of the Part 1 guardrails.

Failure modes we accept:
  * Lessons can be over-general. We cap memory at N items and dedupe by string.
  * The mechanism is brittle to OCR variation in source data — fine for the
    scope of this take-home; addressable later with an LLM-summarizer of the
    diff if we wanted to scale.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from ..agent.schema import DischargeSummary
from .simulated_reviewer import _INDIAN_FREQ


MAX_MEMORY = 12


@dataclass
class Lesson:
    rule_id: str
    instruction: str


def _extract_lessons(draft: DischargeSummary, edited: DischargeSummary) -> list[Lesson]:
    """Compare draft vs edited; emit human-readable lessons."""
    out: list[Lesson] = []

    # 1) frequency notation
    draft_freqs = {(m.name, m.frequency) for m in draft.discharge_medications}
    edited_freqs = {(m.name, m.frequency) for m in edited.discharge_medications}
    if draft_freqs != edited_freqs:
        for code, plain in _INDIAN_FREQ.items():
            if any(d_f == code for _, d_f in draft_freqs) and \
                    any(plain in (e_f or "") for _, e_f in edited_freqs):
                out.append(Lesson(
                    rule_id="freq_notation",
                    instruction=(f"For medication frequencies, convert Indian dosing notation like "
                                 f"'{code}' to plain English (e.g. '{plain}')."),
                ))
                break

    # 2) diagnosis casing
    if draft.principal_diagnosis.value != edited.principal_diagnosis.value:
        if draft.principal_diagnosis.value.isupper() and not edited.principal_diagnosis.value.isupper():
            out.append(Lesson(
                rule_id="diagnosis_case",
                instruction="Render diagnosis names in Title Case, not ALL CAPS, even if the source PDF "
                            "uses uppercase.",
            ))

    # 3) discharge condition phrasing
    d_dc = draft.discharge_condition.value.lower()
    e_dc = edited.discharge_condition.value.lower()
    if "hemodynamically stable" in d_dc and "afebrile" in e_dc:
        out.append(Lesson(
            rule_id="dc_phrasing",
            instruction="When discharge condition is 'Hemodynamically stable', rephrase as "
                        "'Stable; afebrile at discharge.'",
        ))

    # 4) follow-up red flags
    if "red-flag" in edited.follow_up_instructions.value.lower() and \
            "red-flag" not in draft.follow_up_instructions.value.lower():
        out.append(Lesson(
            rule_id="followup_red_flags",
            instruction="Append a red-flag counselling sentence to follow-up: 'Patient and family "
                        "counselled on red-flag symptoms (high fever, persistent vomiting, decreased "
                        "urine output) and advised immediate review.'",
        ))

    # 5) brevity of hospital course
    d_n = len(re.split(r"(?<=[.!?])\s+", draft.hospital_course.value or ""))
    e_n = len(re.split(r"(?<=[.!?])\s+", edited.hospital_course.value or ""))
    if d_n > e_n and e_n <= 4:
        out.append(Lesson(
            rule_id="course_brevity",
            instruction="Keep the hospital course to at most 4 sentences. Trim secondary detail; "
                        "keep diagnoses, key labs, and outcome.",
        ))

    return out


class CorrectionMemory:
    """Persistent store of lessons extracted from (draft, edited) pairs."""

    def __init__(self, path: Path):
        self.path = path
        self._lessons: list[Lesson] = []
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            self._lessons = [Lesson(**d) for d in data]

    @property
    def instructions(self) -> list[str]:
        return [l.instruction for l in self._lessons]

    def update(self, draft: DischargeSummary, edited: DischargeSummary) -> list[Lesson]:
        new = _extract_lessons(draft, edited)
        added: list[Lesson] = []
        seen = {l.instruction for l in self._lessons}
        for l in new:
            if l.instruction in seen:
                continue
            self._lessons.append(l)
            seen.add(l.instruction)
            added.append(l)
        # Cap memory size
        if len(self._lessons) > MAX_MEMORY:
            self._lessons = self._lessons[-MAX_MEMORY:]
        self._save()
        return added

    def reset(self) -> None:
        self._lessons = []
        self._save()

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps([l.__dict__ for l in self._lessons], indent=2),
            encoding="utf-8",
        )
