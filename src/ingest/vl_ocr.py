"""OCR using a vision LLM via Ollama.

Why bother when we already have rapidocr-onnxruntime?
- On dense scanned medical forms (labels stuck to values, no consistent
  word-spacing, hand-annotated cells), classical OCR engines fragment text into
  many short noisy pieces ('IACUTEGASTROENTERITIS', 'OONDTIONADSHARGE').
- A vision LLM has been trained to read at the *document* level and can
  reconstruct words / structure. It also tolerates rotated forms, mixed scripts,
  and faint photocopies better.
- Trade-off: ~10-30 s per page on CPU vs ~2-3 s for RapidOCR. Worth it for the
  patient who matters; cache the result.

Interface mirrors `src/ingest/ocr.py` so the rest of the pipeline can swap
backends with one import change. Output is the same `OCRPage` dataclass.

Backend choice: any Ollama vision-capable model. Defaults to qwen2.5vl:7b
(very strong open-source OCR in this size class). llama3.2-vision:11b and
minicpm-v also work — set DSCRIBE_VL_MODEL.
"""
from __future__ import annotations

import base64
import io
import json
import os
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pypdfium2 as pdfium
import requests
from PIL import Image

from .ocr import OCRLine, OCRPage, _load_cache, _save_cache  # reuse shape + cache I/O


OCR_PROMPT = (
    "Transcribe ALL text visible on this page exactly as it appears. "
    "Preserve line breaks. Do NOT paraphrase, summarize, correct spelling, or invent text. "
    "If a field on a form is blank, write the label followed by nothing (skip to the next line). "
    "If text is illegible, write [illegible]. Output ONLY the transcribed text — no preamble, "
    "no commentary, no markdown."
)


def _encode_pil(img: Image.Image, max_side: int = 1600) -> str:
    """Encode the PIL image as base64 (downscaling to keep prompts small)."""
    w, h = img.size
    scale = min(1.0, max_side / max(w, h))
    if scale < 1.0:
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _call_vl(image_b64: str, *, model: str, host: str, timeout: float) -> str:
    """One Ollama vision call. Returns the model's transcription."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": OCR_PROMPT, "images": [image_b64]}],
        "stream": False,
        "options": {"temperature": 0.0},
    }
    last_err: Optional[Exception] = None
    for attempt in range(3):
        try:
            r = requests.post(f"{host.rstrip('/')}/api/chat", json=payload, timeout=timeout)
            r.raise_for_status()
            return r.json()["message"]["content"]
        except (requests.RequestException, KeyError, json.JSONDecodeError) as e:
            last_err = e
            time.sleep(0.5 * (2 ** attempt))
    raise RuntimeError(f"VL OCR call failed after retries: {last_err}")


def _text_to_lines(text: str) -> list[OCRLine]:
    """Convert the model's flat text output back into per-line OCRLine objects.

    We don't have real bounding boxes from a VL model, so box = empty rect.
    Score = 1.0 (the model is confident; we'll trust its tokens).
    """
    out: list[OCRLine] = []
    for raw in text.splitlines():
        s = raw.strip()
        if not s:
            continue
        out.append(OCRLine(text=s, score=1.0, box=[[0, 0], [0, 0], [0, 0], [0, 0]]))
    return out


def ocr_pdf_vl(
    pdf_path: Path,
    *,
    cache_path: Optional[Path] = None,
    scale: float = 2.0,
    model: Optional[str] = None,
    host: Optional[str] = None,
    timeout: float = 180.0,
    pages: Optional[list[int]] = None,
) -> list[OCRPage]:
    """OCR every page (or `pages` if given) with a vision LLM. Caches to JSON."""
    if cache_path and cache_path.exists() and not pages:
        return _load_cache(cache_path)

    model = model or os.environ.get("DSCRIBE_VL_MODEL", "qwen2.5vl:7b")
    host = host or os.environ.get("DSCRIBE_OLLAMA_HOST", "http://localhost:11434")

    pdf = pdfium.PdfDocument(str(pdf_path))
    page_indices = [p - 1 for p in pages] if pages else list(range(len(pdf)))
    out: list[OCRPage] = []
    for i in page_indices:
        page = pdf[i]
        pil = page.render(scale=scale).to_pil()
        arr = np.array(pil)
        t0 = time.time()
        b64 = _encode_pil(pil)
        try:
            txt = _call_vl(b64, model=model, host=host, timeout=timeout)
        except Exception as e:
            print(f"  page {i+1}  VL FAILED: {e}; recording empty page")
            txt = ""
        lines = _text_to_lines(txt)
        out.append(OCRPage(
            page_number=i + 1,
            width=float(arr.shape[1]),
            height=float(arr.shape[0]),
            lines=lines,
        ))
        print(f"  page {i+1:3d}  {time.time() - t0:5.1f}s  {len(lines):3d} lines  ({model})")

    if cache_path and not pages:
        _save_cache(cache_path, out)
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--model", default=None, help="Override DSCRIBE_VL_MODEL")
    ap.add_argument("--pages", default=None,
                    help="comma-separated 1-indexed page list (e.g. '1,2,46'). Default: all pages.")
    args = ap.parse_args()

    pages = None
    if args.pages:
        pages = [int(p) for p in args.pages.split(",") if p.strip()]

    out = Path(args.cache) if args.cache else None
    result = ocr_pdf_vl(Path(args.pdf), cache_path=out, scale=args.scale,
                       model=args.model, pages=pages)
    print(f"\nOCRed {len(result)} pages -> {out}")
