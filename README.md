# Discharge Summary Agent — Dscribe Take-Home

An agentic AI system that reads a patient's raw source-note PDF and produces a
structured, clinically-safe discharge summary **draft for clinician review**.

## What's in this repo

```
src/
  agent/          ReAct loop, schema, prompts, trace
  ingest/         OCR (rapidocr-onnxruntime), page classifier, in-memory doc index, scenario builder
  llm/            Pluggable client: Ollama (default) or deterministic stub
  tools/          Tool registry the agent dispatches against
  learning/       Part 2 — simulated reviewer, reward, correction memory, eval driver
  main.py         End-to-end CLI runner
data/             Cached OCR output (~regen takes ~3 min on a CPU laptop)
outputs/          Per-run drafts (markdown + JSON), step traces, eval reports
```

## How to run

### One-time setup

```bash
pip install -r requirements.txt
# Install Ollama from https://ollama.com, then in a shell:
ollama pull llama3.2:3b      # ~2 GB, fast on CPU; works for the assignment
# Or use llama3.1 for higher quality (slower)
cp .env.example .env         # then edit DSCRIBE_OLLAMA_MODEL if you changed the model
```

### Run the agent

```bash
# Patient 2, full document (scenario A)
python -m src.main run --pdf "patient 2 (1).pdf" --scenario scenario_a_full --run-id run1

# Same patient with discharge-meds + follow-up pages dropped (forces missing-data handling)
python -m src.main run --pdf "patient 2 (1).pdf" --scenario scenario_b_missing --run-id run2

# Same patient with an injected contradictory diagnosis (forces mark_conflict)
python -m src.main run --pdf "patient 2 (1).pdf" --scenario scenario_c_conflict --run-id run3 --flaky
```

Outputs land under `outputs/<run-id>/`:
- `draft.md`, `draft.json` — the structured discharge summary draft
- `trace.md`, `<run-id>.trace.jsonl` — every agent step (reasoning + action + result + next decision)
- `run_meta.json` — run-level metadata

### Run the Part 2 learning experiment

```bash
python -m src.learning.eval --pdf "patient 2 (1).pdf" --iters 3
```

Writes `outputs/part2_eval/report.md` with a before/after edit-distance table
and per-section breakdown, plus the final correction memory.

### Sanity-check the loop without an LLM

```bash
DSCRIBE_LLM=stub python -m src.main run --pdf "patient 2 (1).pdf" --scenario scenario_a_full --run-id smoke
```

The stub follows a canned 4-step script. Useful for CI and for confirming the
loop's plumbing (tool dispatch, retries, finalize sweep, trace emission) before
the LLM is available.

---

## Part 1 — Agent design

### Loop

ReAct in plain Python (`src/agent/loop.py`):

```
plan -> emit JSON action -> dispatch tool -> observe -> next iteration
```

- One **JSON action per turn** (`{reasoning, action, args, next}`). The LLM
  never invokes a tool directly — the loop parses JSON and dispatches. This
  makes the trace trivially machine-readable and identical across LLM backends.
- **Hard step cap** (`max_steps`, default 24). The loop cannot run forever.
- **Tool failures** are caught at three layers:
  1. Each tool returns `ToolResult(ok=False, error=...)` instead of raising.
  2. Read-only tools (`search_documents`, `read_page`, `check_drug_interactions`)
     auto-retry once on transient failures.
  3. The loop has a final `try/except` that converts any unexpected raise into
     a tool result. **The agent is never told a failed call succeeded.**
- **LLM JSON-parse failures** trigger up to two re-prompts asking for valid JSON.
  After that the loop terminates with `terminated_reason="llm_parse_failure"`
  rather than crashing.
- **Finalize sweep**: whether the agent calls `finalize` or hits the step cap,
  any required field still missing is automatically flagged for clinician review.

### Tools

All tools take `(AgentState, args) -> ToolResult` (`src/tools/registry.py`):

| Tool | Purpose |
|---|---|
| `list_doc_types` | overview map: doc-type -> page numbers |
| `search_documents` | keyword search across OCRed pages |
| `read_page` | full OCR text of one page |
| `record_field` | record a structured field; **confirmed values require a citation** |
| `record_medication` | record an admission/discharge med item with citation |
| `reconcile_medications` | diff admission vs discharge lists; emit add/stop/dose-change events |
| `check_drug_interactions` | mock external interaction lookup; findings auto-flag |
| `mark_conflict` | record disagreement between sources instead of picking one |
| `flag_for_clinician` | escalate a free-form concern |
| `finalize` | sweep missing required fields, end the loop |

### No-fabrication guardrail

Three layers of defence:

1. **Schema-level.** Every `Sourced` field carries a `status` enum
   (`confirmed | missing | pending | conflict | flag`) and an optional
   `Citation(page, quote)`. The renderer draws different tags for each status
   — a missing field is never silently rendered as empty.
2. **Tool-level.** `record_field(status="confirmed", ...)` **fails** unless the
   caller supplies a `page` + `quote` citation. There is no way to write a
   confirmed value without sourcing it. The same applies to `record_medication`.
3. **Loop-level.** `finalize` sweeps every required field; any field still
   `missing` is auto-appended to `flags_for_review` so the clinician sees it.

### Handling pending / missing / conflicting data

- Pending labs: `record_field(field="pending_results", status="pending", ...)` — renders as `_[PENDING — …]_`.
- Missing fields: explicit `status="missing"` (the schema default) — never blank.
- Conflicts: `mark_conflict` preserves both options + citations and adds a flag.

### Medication reconciliation

`reconcile_medications` builds a diff (name + dose + frequency) between
admission and discharge lists and emits a `MedicationChange` for each
add / stop / dose change. Any change with `reason_documented=False` is marked
`requires_reconciliation=True` and rendered with a "RECONCILIATION REQUIRED"
tag in the draft.

### Drug interaction check

`check_drug_interactions` is a mock external service with a toy interaction
table. Any returned finding is automatically appended to `flags_for_review`
and surfaced in the draft under its own section.

### Observability — the trace

Every step writes a JSONL line: `{step, timestamp, reasoning, action, args,
result_ok, result_summary, error, next_decision}`. We also render a
human-readable markdown version (`outputs/<run-id>/trace.md`).

---

## Part 2 — Learning from doctor edits

### Reward

`src/learning/reward.py` computes per-section normalized Levenshtein distance
between the agent's draft and the simulated reviewer's edited version, then
averages across sections. Reward = `1 - avg_distance`. Lower edit distance =
less reviewer effort = higher reward.

### Simulated reviewer

`src/learning/simulated_reviewer.py` applies five hidden rules:

1. Translate Indian dosing notation (`1-0-1`) to plain English.
2. Render diagnoses in Title Case (not ALL CAPS).
3. Rephrase "Hemodynamically stable" -> "Stable; afebrile at discharge."
4. Append a red-flag-counselling sentence to follow-up.
5. Cap hospital course at 4 sentences.

These rules are **deliberately stylistic, not safety-critical**. That keeps the
optimization from giving the agent license to fabricate medicine.

### Learning mechanism — correction memory

We do **not** fine-tune. Instead, after each (draft, edited) pair we extract
human-readable lessons (`src/learning/correction_memory.py`) and inject them
as bullet-pointed "CORRECTION-MEMORY" lines in the next run's system prompt.

Why not DPO/SFT?
- **Cold-start friendly.** Works after a single pair. DPO/SFT need hundreds.
- **Auditable.** Every lesson is a sentence a clinician can read and remove.
- **Safety-preserving.** Lessons are style guidance applied on top of Part 1's
  schema/tool/loop guardrails. They cannot override `record_field`'s citation
  requirement or the missing-field sweep.

### Before/after results

Run `python -m src.learning.eval --iters 2` (defaults to 2; each iter is
~10 min on CPU). The eval runs the agent on two training scenarios each
iteration, accumulates lessons, then evaluates on a **held-out**
`scenario_c_conflict` that never contributes to the memory.

The report (`outputs/part2_eval/report.md`) shows three numbers because
edit distance alone is misleading:

| Metric | What it tells you |
|---|---|
| **avg edit distance (all sections)** | Average over every section. Empty draft vs empty edited counts as 0 — flattering the agent when it didn't extract anything. |
| **avg edit distance (filled sections only)** | Average only over sections where draft or edited had content. Honest edit burden on what was actually produced. |
| **extraction coverage** | Fraction of sections populated. Watch this alongside edit distance — a learner that lowered edit distance by **extracting less** would show a coverage drop, exposing the regression. |

The shipped eval (3 iterations, qwen2.5:7b on a CUDA GPU — ~5 min wall-clock)
produced:

| Iter | Train edit dist (filled) | Train coverage | Held-out edit dist (filled) | **Held-out coverage** |
|------|-------------------------:|---------------:|-----------------------------:|----------------------:|
| 0 | 0.262 | 0.44 | 0.000 | **0.33** |
| 1 | 0.247 | 0.33 | 0.203 | **0.56** |
| 2 | 0.253 | 0.39 | 0.203 | **0.56** |

The story:

- **Held-out coverage rose 70%** (0.33 → 0.56) — the agent learned to populate
  more sections on a scenario whose pairs were never used to derive lessons.
- **Filled edit distance stayed ~flat** — the agent extracts more without
  drifting further from the reviewer's preferred style on each filled section.
- **Held-out filled distance went 0.000 → 0.203 — and that's a good thing**.
  The 0.000 in iter 0 was an artifact of empty-vs-empty section comparisons.
  Once coverage rose, real content appeared for the reviewer to actually edit,
  so the metric became honest.
- **2 lessons accumulated** in correction memory (diagnosis case, hospital
  course brevity). With a stronger LLM populating more sections, the
  frequency-notation, discharge-condition-phrasing and follow-up-red-flags
  rules would also fire and accumulate more lessons.

The full report and per-iteration diffs are in
[outputs/part2_eval/](outputs/part2_eval/).

### Safety of the learning loop

The reward only depends on style/format edits. It cannot reward fabrication:

- The agent still must call `record_field` to populate the draft, and that
  call still rejects confirmed values without a citation.
- The simulated reviewer never asks the agent to add a clinical fact that
  isn't sourced — it only restyles existing fields.
- The finalize sweep still flags missing required fields no matter how much
  edit distance has been reduced elsewhere.

The agent can shorten edit distance by adopting house style, but it cannot
shorten it by inventing facts — because invented facts get rejected at tool
dispatch, not at the reward step.

---

## Demo guide (for the 3-5 min video)

The assignment requires the video to show:
1. A run on at least 2 patients (or scenarios), including one with missing/pending data or a conflict.
2. A walk-through of a step trace, pointing out a moment where the agent chose to flag/escalate rather than guess.
3. (If attempting Part 2) the before/after improvement.

Suggested script:

| Time | Action | Files to show |
|---|---|---|
| 0:00 | Open the README, show the architecture and tool list. | `README.md`, `src/tools/registry.py` |
| 0:45 | Show the source PDF preview and the OCR cache. | `patient 2 (1).pdf`, `data/patient_2/all_pages.txt` |
| 1:15 | Run scenario A live: `python -m src.main run --pdf "patient 2 (1).pdf" --scenario scenario_a_full --run-id demo_a` | terminal |
| 2:30 | Open the trace and walk through the steps. Highlight a `mark_missing` / `flag_for_clinician` step where the agent did NOT guess. | `outputs/demo_a/trace.md` |
| 3:15 | Run scenario B (masked pages) — show it correctly marks discharge meds + follow-up missing instead of inventing them. | terminal + `outputs/demo_b/draft.md` |
| 4:00 | Show Part 2 eval report and per-iteration draft diffs. | `outputs/part2_eval/report.md`, `outputs/part2_eval/iter1_*/edited.md` |
| 4:30 | Closing: open the README "Safety of the learning loop" section, narrate that lessons are auditable and the no-fabrication guardrail is enforced at tool dispatch, not at the reward step. | `README.md` |

## Limitations

- **OCR errors propagate.** Drug names like `LOPIRAMIDE` (likely "Loperamide")
  and `MEFTAL-SPAS` are spelled noisily. Citations always include the verbatim
  OCR quote so the clinician sees what we read. A real deployment would
  cross-check med names against a drug dictionary.
- **Single patient PDF.** Scenarios B and C are synthesized from the same PDF
  by masking pages / injecting a contradictory line — clearly labelled. A real
  eval needs multiple distinct patients.
- **Toy drug-interaction table.** Real systems would call Lexicomp / Micromedex.
- **Page classifier is keyword-based.** Fast and auditable, but ~37% of pages
  fall into `other`. Easy to upgrade to BM25 / embeddings / LLM.
- **Local LLM ceiling.** qwen2.5:7b is what shipped — fast on a CUDA GPU
  (~100 tok/s, each scenario completes in ~30 s) but conservative on noisy
  OCR. Many free-text fields end up safely marked missing rather than
  extracted; this is the no-fabrication guardrail working as intended, but it
  means the demo populates fewer sections than a stronger model would.
  Upgrade path (no code change required):

  ```bash
  ollama pull qwen2.5:14b    # ~9 GB, fits in 11 GB VRAM
  DSCRIBE_OLLAMA_MODEL=qwen2.5:14b python -m src.main run ...
  DSCRIBE_OLLAMA_MODEL=qwen2.5:14b python -m src.learning.eval --iters 3
  ```

  An A/B with `qwen2.5vl:7b` as the OCR backend (`--ocr vl`) is also wired up
  in [`src/ingest/vl_ocr.py`](src/ingest/vl_ocr.py) but un-shipped — slow on CPU
  internet pulls during development, easy to enable after pulling the model.

## What I'd do with more time

- **Replace correction memory with DPO** once enough (draft, edited) pairs are
  accumulated; keep correction memory as a cold-start cushion.
- **Clinician-facing UI** that surfaces flags first, then the draft.
- **Provenance highlighting**: link each rendered field back to the OCR
  bounding box on the source page.
- **Stronger conflict detection** using sentence-level paraphrase matching.
- **More diverse held-out cases** — the synthesized scenarios stress specific
  guardrails but don't capture distribution shift across hospitals.
