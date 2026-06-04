"""Part 2 experiment driver: before/after improvement curve.

Procedure:
  1. Run the agent on the training scenarios with an EMPTY correction memory.
     Score each draft against the simulated reviewer. This is the BEFORE baseline.
  2. For each iteration, accumulate lessons from the (draft, edited) pairs into
     correction memory, then re-run.
  3. Final iteration includes a held-out scenario (NOT used to derive lessons)
     to check the improvement generalizes rather than overfits.
  4. Report avg edit distance per iteration and a per-section breakdown.

Run:
    python -m src.learning.eval --pdf "patient 2 (1).pdf" --iters 3
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

from ..agent.loop import run_agent
from ..agent.schema import DischargeSummary
from ..ingest.classifier import classify_all
from ..ingest.index import DocumentIndex
from ..ingest.ocr import _load_cache
from ..ingest.scenarios import SCENARIOS
from ..llm.client import make_client
from .correction_memory import CorrectionMemory
from .reward import ScoreBreakdown, score
from .simulated_reviewer import review


TRAIN_SCENARIOS = ["scenario_a_full", "scenario_b_missing"]
HELDOUT_SCENARIO = "scenario_c_conflict"


@dataclass
class IterationResult:
    iteration: int
    memory_size: int
    train_scores: dict[str, ScoreBreakdown]
    heldout_score: Optional[ScoreBreakdown]
    new_lessons: list[str]

    def to_dict(self) -> dict:
        return {
            "iteration": self.iteration,
            "memory_size": self.memory_size,
            "train_avg_distance": (
                sum(s.avg_distance for s in self.train_scores.values()) / len(self.train_scores)
                if self.train_scores else None
            ),
            "heldout_avg_distance": self.heldout_score.avg_distance if self.heldout_score else None,
            "new_lessons": self.new_lessons,
            "per_scenario": {k: asdict(v) for k, v in self.train_scores.items()},
            "heldout": asdict(self.heldout_score) if self.heldout_score else None,
        }


def run_one(index_pages, scenario_name: str, memory: CorrectionMemory, run_id: str,
            out_dir: Path) -> tuple[DischargeSummary, "ScoreBreakdown"]:
    pages = SCENARIOS[scenario_name](index_pages)
    classified = classify_all(pages)
    index = DocumentIndex(classified)
    llm = make_client()
    result = run_agent(
        index=index, llm=llm, run_id=run_id, out_dir=out_dir,
        correction_memory=memory.instructions,
    )
    rev = review(result.summary)
    sc = score(result.summary, rev.edited)
    # Persist draft + edited for inspection
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "draft.md").write_text(result.summary.to_markdown(), encoding="utf-8")
    (out_dir / "edited.md").write_text(rev.edited.to_markdown(), encoding="utf-8")
    (out_dir / "score.json").write_text(json.dumps({
        "scenario": scenario_name, "avg_distance": sc.avg_distance,
        "by_section": sc.by_section, "rules_fired": rev.rules_fired,
    }, indent=2), encoding="utf-8")
    return result.summary, sc


def evaluate(pdf: Path, cache: Path, iters: int, out_root: Path,
             reset_memory: bool = True) -> list[IterationResult]:
    pages = _load_cache(cache)
    memory = CorrectionMemory(out_root / "correction_memory.json")
    if reset_memory:
        memory.reset()

    results: list[IterationResult] = []
    for it in range(iters):
        train_scores: dict[str, ScoreBreakdown] = {}
        # For each scenario this iteration: run, score, update memory
        for sc_name in TRAIN_SCENARIOS:
            run_id = f"iter{it}_{sc_name}"
            draft, sb = run_one(pages, sc_name, memory, run_id, out_root / run_id)
            train_scores[sc_name] = sb
            rev = review(draft)
            added = memory.update(draft, rev.edited)

        # Held-out evaluation (does NOT update memory)
        held_run_id = f"iter{it}_{HELDOUT_SCENARIO}_heldout"
        held_draft, held_sb = run_one(pages, HELDOUT_SCENARIO, memory, held_run_id,
                                      out_root / held_run_id)

        results.append(IterationResult(
            iteration=it,
            memory_size=len(memory.instructions),
            train_scores=train_scores,
            heldout_score=held_sb,
            new_lessons=memory.instructions.copy(),
        ))

    return results


def write_report(results: list[IterationResult], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = [r.to_dict() for r in results]
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # markdown report
    lines = ["# Part 2 — Before/After Edit-Burden Eval", "",
             "Two metrics:",
             "- **avg edit distance (all sections)** — averages over every section. Empty draft vs empty edited is counted as 0.",
             "- **avg edit distance (filled sections only)** — averages only over sections where draft OR edited had content. "
             "This is the honest measure of edit burden where the agent actually produced something.",
             "- **extraction coverage** — fraction of sections the agent populated. Watch this alongside edit distance: "
             "the learner could trivially lower edit distance by extracting LESS. Coverage should not drop.",
             ""]
    lines.append("| Iter | Train avg dist (all) | Train avg dist (filled) | Train coverage | Held-out avg dist (filled) | Held-out coverage | Memory |")
    lines.append("|------|---------------------:|------------------------:|---------------:|---------------------------:|------------------:|-------:|")
    for r in results:
        if r.train_scores:
            ta_all = sum(s.avg_distance for s in r.train_scores.values()) / len(r.train_scores)
            ta_f = sum(s.avg_distance_filled for s in r.train_scores.values()) / len(r.train_scores)
            cov = sum(s.extraction_coverage for s in r.train_scores.values()) / len(r.train_scores)
        else:
            ta_all = ta_f = cov = float("nan")
        ho_f = r.heldout_score.avg_distance_filled if r.heldout_score else float("nan")
        ho_cov = r.heldout_score.extraction_coverage if r.heldout_score else float("nan")
        lines.append(f"| {r.iteration} | {ta_all:.3f} | {ta_f:.3f} | {cov:.2f} | {ho_f:.3f} | {ho_cov:.2f} | {r.memory_size} |")
    lines.append("")

    # per-section breakdown for the last iteration
    if results:
        last = results[-1]
        lines.append(f"## Per-section edit distance — iteration {last.iteration}")
        for name, sb in last.train_scores.items():
            lines.append(f"### {name}")
            for sec, d in sb.by_section.items():
                lines.append(f"- {sec}: {d:.3f}")
            lines.append("")
        if last.heldout_score:
            lines.append(f"### {HELDOUT_SCENARIO} (held-out)")
            for sec, d in last.heldout_score.by_section.items():
                lines.append(f"- {sec}: {d:.3f}")
            lines.append("")
        lines.append("## Final correction memory")
        for inst in last.new_lessons:
            lines.append(f"- {inst}")

    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", default="patient 2 (1).pdf")
    ap.add_argument("--cache", default="data/patient_2/ocr.json")
    ap.add_argument("--iters", type=int, default=2)
    ap.add_argument("--out", default="outputs/part2_eval")
    ap.add_argument("--no-reset", action="store_true",
                    help="Keep existing correction memory instead of resetting.")
    args = ap.parse_args()

    results = evaluate(
        pdf=Path(args.pdf), cache=Path(args.cache),
        iters=args.iters, out_root=Path(args.out),
        reset_memory=not args.no_reset,
    )
    write_report(results, Path(args.out))
    print(f"\nWrote {Path(args.out)/'report.md'}")
    for r in results:
        ta = (sum(s.avg_distance for s in r.train_scores.values()) / len(r.train_scores)) if r.train_scores else float("nan")
        ho = r.heldout_score.avg_distance if r.heldout_score else float("nan")
        print(f"  iter {r.iteration}: train avg dist = {ta:.3f}, held-out = {ho:.3f}, memory = {r.memory_size}")


if __name__ == "__main__":
    main()
