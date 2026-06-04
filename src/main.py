"""End-to-end runner: OCR -> classify -> agent loop -> write outputs.

Usage:
    python -m src.main run --pdf "patient 2 (1).pdf" --scenario scenario_a_full --run-id run1
    python -m src.main run --pdf "patient 2 (1).pdf" --scenario scenario_b_missing --run-id run2
    python -m src.main run --pdf "patient 2 (1).pdf" --scenario scenario_c_conflict --run-id run3 --flaky

Env vars:
    DSCRIBE_LLM      = "ollama" (default) | "stub"
    DSCRIBE_OLLAMA_MODEL  = "llama3.1" (default)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .agent.loop import run_agent
from .ingest.classifier import classify_all
from .ingest.index import DocumentIndex
from .ingest.ocr import _load_cache, ocr_pdf
from .ingest.scenarios import SCENARIOS
from .ingest.vl_ocr import ocr_pdf_vl
from .llm.client import make_client


def load_or_ocr(pdf_path: Path, cache_path: Path, backend: str = "rapidocr"):
    if cache_path.exists():
        return _load_cache(cache_path)
    if backend == "vl":
        return ocr_pdf_vl(pdf_path, cache_path=cache_path)
    return ocr_pdf(pdf_path, cache_path=cache_path)


def cmd_run(args):
    pdf = Path(args.pdf)
    cache = Path(args.cache or f"data/patient_2/ocr_{args.ocr}.json")
    pages = load_or_ocr(pdf, cache, backend=args.ocr)
    pages = SCENARIOS[args.scenario](pages)
    classified = classify_all(pages)
    index = DocumentIndex(classified)

    llm = make_client()
    correction_memory: list[str] = []
    if args.correction_memory and Path(args.correction_memory).exists():
        correction_memory = json.loads(Path(args.correction_memory).read_text(encoding="utf-8"))

    out_dir = Path("outputs") / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    result = run_agent(
        index=index,
        llm=llm,
        run_id=args.run_id,
        out_dir=out_dir,
        max_steps=args.max_steps,
        correction_memory=correction_memory,
        flaky_mode=args.flaky,
    )

    # Write outputs
    (out_dir / "draft.json").write_text(
        result.summary.model_dump_json(indent=2), encoding="utf-8")
    (out_dir / "draft.md").write_text(result.summary.to_markdown(), encoding="utf-8")
    (out_dir / "trace.md").write_text(result.trace.to_markdown(), encoding="utf-8")
    (out_dir / "run_meta.json").write_text(json.dumps({
        "run_id": args.run_id,
        "scenario": args.scenario,
        "step_count": result.step_count,
        "terminated_reason": result.terminated_reason,
        "flags_count": len(result.flags),
        "llm_backend": os.environ.get("DSCRIBE_LLM", "ollama"),
    }, indent=2), encoding="utf-8")

    print(f"\n=== Run {args.run_id} ===")
    print(f"Scenario:          {args.scenario}")
    print(f"Steps:             {result.step_count}")
    print(f"Terminated:        {result.terminated_reason}")
    print(f"Flags raised:      {len(result.flags)}")
    print(f"Outputs:           {out_dir}/")


def build_parser():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--pdf", required=True)
    r.add_argument("--cache", default=None)
    r.add_argument("--scenario", default="scenario_a_full", choices=list(SCENARIOS.keys()))
    r.add_argument("--run-id", required=True)
    r.add_argument("--max-steps", type=int, default=24)
    r.add_argument("--flaky", action="store_true",
                   help="Inject simulated transient tool failures.")
    r.add_argument("--correction-memory", default=None,
                   help="Path to JSON list[str] of past reviewer lessons (Part 2).")
    r.add_argument("--ocr", choices=["rapidocr", "vl"], default="rapidocr",
                   help="OCR backend: 'rapidocr' (fast, pip-only) or 'vl' (vision LLM via Ollama).")
    r.set_defaults(func=cmd_run)
    return ap


if __name__ == "__main__":
    args = build_parser().parse_args()
    args.func(args)
