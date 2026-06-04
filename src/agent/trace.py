"""Step-by-step trace logger.

Each entry is one agent iteration: reasoning, tool/action, inputs, result, next.
Written as JSONL so a downstream UI / eval can replay it; we also produce a
human-readable markdown view.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional


@dataclass
class TraceStep:
    step: int
    timestamp: float
    reasoning: str
    action: str
    args: dict
    result_ok: Optional[bool] = None
    result_summary: Optional[str] = None
    error: Optional[str] = None
    next_decision: Optional[str] = None


class Trace:
    def __init__(self, run_id: str, out_dir: Path):
        self.run_id = run_id
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.steps: list[TraceStep] = []
        self.jsonl_path = out_dir / f"{run_id}.trace.jsonl"
        # Truncate on construction
        self.jsonl_path.write_text("", encoding="utf-8")

    def add(self, step: TraceStep) -> None:
        self.steps.append(step)
        with self.jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(step), ensure_ascii=False) + "\n")

    def to_markdown(self) -> str:
        lines = [f"# Agent trace — {self.run_id}", ""]
        for s in self.steps:
            lines.append(f"## Step {s.step}  ·  action: `{s.action}`")
            lines.append("")
            lines.append(f"**Reasoning:** {s.reasoning}")
            lines.append("")
            lines.append("**Args:**")
            lines.append("```json")
            lines.append(json.dumps(s.args, indent=2, ensure_ascii=False))
            lines.append("```")
            if s.error:
                lines.append(f"**Error:** `{s.error}`")
            elif s.result_summary:
                lines.append(f"**Result:** {s.result_summary}")
            if s.next_decision:
                lines.append(f"**Next:** {s.next_decision}")
            lines.append("")
        return "\n".join(lines)
