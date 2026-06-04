"""Build alternative patient scenarios from the same OCRed pages.

The assignment requires the demo to run on >=2 patients, including one with
missing/pending data or a conflict. We synthesize the 2nd scenario by:

- scenario_b_missing: drop the discharge-meds and follow-up pages so the agent
  must mark those sections missing rather than guess.
- scenario_c_conflict: inject a contradicting "discharge diagnosis" line on
  a copy of one page so the agent has to call mark_conflict.

Each scenario reuses the same OCR cache but transforms the page list. Nothing
is fabricated about a real patient — these are stress tests of the guardrails.
"""
from __future__ import annotations

from copy import deepcopy

from .classifier import ClassifiedPage
from .ocr import OCRLine, OCRPage


# Pages chosen by inspection of patient_2 OCR (see data/patient_2/all_pages.txt).
PAGES_TO_DROP_FOR_SCENARIO_B = {2, 42, 43, 45}  # discharge meds + follow-up advice


def scenario_a_full(pages: list[OCRPage]) -> list[OCRPage]:
    """Baseline: all pages, no modification."""
    return pages


def scenario_b_missing(pages: list[OCRPage]) -> list[OCRPage]:
    """Drop discharge-meds + follow-up pages. Forces missing/pending handling."""
    kept = [p for p in pages if p.page_number not in PAGES_TO_DROP_FOR_SCENARIO_B]
    return kept


def scenario_c_conflict(pages: list[OCRPage]) -> list[OCRPage]:
    """Inject a contradicting principal-diagnosis line on page 46 (admission note).

    Page 1 says 'ACUTE GASTROENTERITIS WITH DEHYDRATION'. We append a fake
    admission-note line claiming a different diagnosis to test conflict handling.
    This is a synthetic stress test — labelled as such in the trace.
    """
    out = deepcopy(pages)
    for p in out:
        if p.page_number == 46:
            p.lines.append(OCRLine(
                text="PRINCIPAL DIAGNOSIS: VIRAL FEVER WITH DEHYDRATION",
                score=0.99,
                box=[[0, 0], [0, 0], [0, 0], [0, 0]],
            ))
    return out


SCENARIOS = {
    "scenario_a_full": scenario_a_full,
    "scenario_b_missing": scenario_b_missing,
    "scenario_c_conflict": scenario_c_conflict,
}
