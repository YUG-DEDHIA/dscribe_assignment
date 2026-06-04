"""Classify each OCRed page into a document type using simple keyword heuristics.

We deliberately keep this lightweight (no LLM) so the classification is
auditable and cheap. The agent later uses these labels via search_documents /
read_section tools.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .ocr import OCRPage


DOC_TYPES = [
    "discharge_summary",
    "admission_note",
    "progress_note",
    "lab_report",
    "medication_record",
    "consent_form",
    "vitals_chart",
    "imaging_report",
    "nursing_note",
    "consultation_note",
    "other",
]


# Each rule: (doc_type, keywords any-of, score per hit)
RULES: list[tuple[str, list[str], int]] = [
    ("discharge_summary",
     ["discharge summary", "discharge advice", "course in the hospital", "condition on discharge",
      "advice on discharge", "discharge instructions", "ondischarge", "courseinthehospital"], 8),
    ("admission_note",
     ["admission note", "history of present illness", "chief complaint", "c/o", "past history",
      "on admission", "general examination"], 4),
    ("progress_note",
     ["progress note", "daily note", "soap", "follow up note"], 3),
    ("lab_report",
     ["laboratory", "biochemistry", "hematology", "haematology", "hemogram", "haemogram",
      "complete blood count", "urea", "creatinine", "sodium", "potassium", "electrolytes",
      "urine routine", "stool routine", "lipid profile", "lft", "rft", "tsh", "t3", "t4",
      "bilirubin", "hb", "rbc", "wbc", "platelet", "report", "specimen", "reference range"], 1),
    ("medication_record",
     ["medication record", "drug chart", "treatment chart", "med chart", "medication name",
      "tab.", "cap.", "inj.", "syp.", "rx", "treatment given", "iv fluids"], 1),
    ("consent_form",
     ["consent", "i hereby consent", "informed consent", "patient signature"], 3),
    ("vitals_chart",
     ["vital", "pulse", "bp", "spo2", "temperature chart", "observation chart"], 1),
    ("imaging_report",
     ["usg", "ultrasound", "ct scan", "mri", "x-ray", "xray", "radiology",
      "impression:", "imaging"], 2),
    ("nursing_note",
     ["nursing note", "nursing assessment", "nurse signature"], 3),
    ("consultation_note",
     ["consultation", "opinion sought", "referral", "cross consultation"], 2),
]


@dataclass
class ClassifiedPage:
    page_number: int
    doc_type: str
    confidence: float
    text: str
    matched_keywords: list[str] = field(default_factory=list)


def classify_page(page: OCRPage) -> ClassifiedPage:
    text_lc = page.text.lower()
    # OCR loses whitespace; also match against a space-collapsed copy.
    text_dense = "".join(text_lc.split())
    scores: dict[str, float] = {}
    matches: dict[str, list[str]] = {}
    for doc_type, keywords, weight in RULES:
        for kw in keywords:
            kw_dense = "".join(kw.split())
            if kw in text_lc or kw_dense in text_dense:
                scores[doc_type] = scores.get(doc_type, 0.0) + weight
                matches.setdefault(doc_type, []).append(kw)

    if not scores:
        return ClassifiedPage(page_number=page.page_number, doc_type="other",
                              confidence=0.0, text=page.text)

    best = max(scores.items(), key=lambda kv: kv[1])
    total = sum(scores.values())
    conf = best[1] / total if total else 0.0
    return ClassifiedPage(
        page_number=page.page_number,
        doc_type=best[0],
        confidence=conf,
        text=page.text,
        matched_keywords=matches.get(best[0], []),
    )


def classify_all(pages: list[OCRPage]) -> list[ClassifiedPage]:
    return [classify_page(p) for p in pages]


def summarize(classified: list[ClassifiedPage]) -> dict:
    counts: dict[str, int] = {}
    pages_by_type: dict[str, list[int]] = {}
    for p in classified:
        counts[p.doc_type] = counts.get(p.doc_type, 0) + 1
        pages_by_type.setdefault(p.doc_type, []).append(p.page_number)
    return {"counts": counts, "pages_by_type": pages_by_type}
