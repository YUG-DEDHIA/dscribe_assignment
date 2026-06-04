"""OCR a scanned PDF into per-page text + bounding-box metadata.

We use pypdfium2 to render and rapidocr-onnxruntime (no admin install, pure pip)
to recognize text. Results are cached to JSON so re-runs are free.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pypdfium2 as pdfium
from rapidocr_onnxruntime import RapidOCR


@dataclass
class OCRLine:
    text: str
    score: float
    box: list[list[float]]


@dataclass
class OCRPage:
    page_number: int          # 1-indexed
    width: float
    height: float
    lines: list[OCRLine]

    @property
    def text(self) -> str:
        return "\n".join(line.text for line in self.lines)


def render_pdf_pages(pdf_path: Path, scale: float = 2.0) -> Iterable[tuple[int, np.ndarray]]:
    pdf = pdfium.PdfDocument(str(pdf_path))
    for i in range(len(pdf)):
        page = pdf[i]
        pil = page.render(scale=scale).to_pil()
        yield i + 1, np.array(pil)


def ocr_pdf(pdf_path: Path, cache_path: Path | None = None, scale: float = 2.0) -> list[OCRPage]:
    """OCR every page of the PDF, return a list of OCRPage. Caches to disk."""
    if cache_path and cache_path.exists():
        return _load_cache(cache_path)

    engine = RapidOCR()
    pages: list[OCRPage] = []
    for page_num, arr in render_pdf_pages(pdf_path, scale=scale):
        t0 = time.time()
        result, _ = engine(arr)
        lines: list[OCRLine] = []
        if result:
            for box, txt, score in result:
                lines.append(OCRLine(text=str(txt), score=float(score), box=box))
        h, w = arr.shape[0], arr.shape[1]
        pages.append(OCRPage(page_number=page_num, width=float(w), height=float(h), lines=lines))
        print(f"  page {page_num:3d}  {time.time() - t0:5.1f}s  {len(lines):3d} lines")

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        _save_cache(cache_path, pages)
    return pages


def _save_cache(path: Path, pages: list[OCRPage]) -> None:
    data = [
        {
            "page_number": p.page_number,
            "width": p.width,
            "height": p.height,
            "lines": [asdict(l) for l in p.lines],
        }
        for p in pages
    ]
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_cache(path: Path) -> list[OCRPage]:
    data = json.loads(path.read_text(encoding="utf-8"))
    pages: list[OCRPage] = []
    for d in data:
        lines = [OCRLine(**l) for l in d["lines"]]
        pages.append(
            OCRPage(
                page_number=d["page_number"],
                width=d["width"],
                height=d["height"],
                lines=lines,
            )
        )
    return pages


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--scale", type=float, default=2.0)
    args = ap.parse_args()

    out = Path(args.cache) if args.cache else None
    pages = ocr_pdf(Path(args.pdf), cache_path=out, scale=args.scale)
    print(f"OCRed {len(pages)} pages -> {out}")
