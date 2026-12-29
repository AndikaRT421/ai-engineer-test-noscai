# AI Engineer — Practical Exercise (ClinicOS / NoscAi)

- **Timebox:** 60–90 minutes (please stop at 90 minutes — we value judgment over polish)
- **AI Policy:** You may use any AI coding tools you normally use (Claude Code, Cursor, Copilot, etc.). In our follow-up call, we will walk through your code line by line and make a small live change together.
- **Data Notice:** All notes in `data/clinical_notes.json` are 100% synthetic.

## Task

Build a small Python script or service that takes the 5 synthetic German clinical notes in [`data/clinical_notes.json`](./data/clinical_notes.json) and extracts a strict JSON structure per note:

- `symptoms`: `string[]`
- `medications`: `Array<{ name: string, dose: string | null, status: "active" | "stopped" | "prescribed" | "uncertain" }>`
- `allergies_or_warnings`: `string[]`
- `follow_up_actions`: `string[]`
- `uncertainty_flags`: `string[]` (anything missing, ambiguous, or requiring doctor verification)

## Requirements

1. Enforce a strict schema (e.g., Pydantic) with validation and retry/fallback handling.
2. Never hallucinate doses, dates, or diagnoses — uncertain or incomplete information (such as `note_03`, `note_04`, `note_05`) must surface in `uncertainty_flags` with `null` / `"uncertain"` values.
3. Add a lightweight evaluation script (at least 5 automated checks covering schema validity, no fabricated values, and medication status accuracy) and log latency + estimated token cost per note.
4. Keep everything runnable locally (README with a 2-command setup; you may use any LLM API or a clean mock/local model interface with real prompt + evaluation logic).

## Deliverables (within 72 hours)

1. Link to a Git repository (public or private invite, no proprietary code).
2. A **5-to-6-line Decision Log** in `README.md`: what you built first, the biggest tradeoff you made, where AI tools helped or fell short, and what you would improve with another day.
3. A **3-to-5-minute Loom video** (screen + voice): demo your run + eval output and walk us through your design choices.

---

# Solution

## Setup

Prerequisites: Python 3.12+, [uv](https://docs.astral.sh/uv/), and [Ollama](https://ollama.com) with the model pulled (`ollama pull qwen3:8b`).

```bash
uv sync
uv run extract.py && uv run evaluate.py
```

- Add `--lang de` or `--lang en` to either script to run only one language (the default is both).
- Optional: copy `.env.example` to `.env` to set the Ollama host, turn on an LLM judge (`JUDGE_MODEL`), or use the Anthropic API (`LLM_PROVIDER=anthropic`).

## How it works

| File | Purpose |
|---|---|
| `schema.py` | Strict Pydantic schema (`Medication`, `Extraction`): fixed status values, nullable dose, no extra fields. |
| `llm.py` | `ask_json()` calls Ollama or Anthropic and passes the schema as the output format, so the model can only write JSON in that shape. |
| `extract.py` | Prompt → Pydantic validation → retry with the error (max 3) → fallback flagged for manual review. Removes doses whose numbers are not in the note (sets them to `null` / `"uncertain"` with a flag). Logs latency, tokens and estimated cost per note. Writes `output/extractions_de.json` and `output/extractions_en.json`. |
| `evaluate.py` | 8 checks per note against `data/ground_truth_de.json` / `data/ground_truth_en.json`: `schema_valid`, `no_invented_numbers`, `no_invented_medications`, `all_medications_found`, `medication_status_correct`, `dose_correct`, `uncertainty_flagged`, `key_terms_mentioned`. Optional LLM judge (advice only, does not change pass/fail). |

## Decision Log

- **Built first:** the Pydantic schema and one extraction call to a local Qwen3 8B (Ollama) with the schema as the output format; then retry/fallback, the dose check and the evaluation.
- **Biggest tradeoff:** a free local 8B model keeps the notes on my machine, but its answers change between runs, so I added deterministic checks (dose and number checks) instead of trusting the model.
- **Language:** I don't speak German, so I extract a German version (closest to the source) and an English version (for review), each with its own ground truth.
- **Where AI tools helped:** Claude Code wrote the first version of the code, the checks and the ground truth quickly.
- **Where AI tools fell short:** the first version was over-engineered and I had to simplify it; the AI-written ground truth needs human review; the MedGemma 2 judge does not load on my Ollama version yet.
- **With another day:** temperature 0 and repeated runs to measure variance, fix missed doses (e.g. Amlodipine in note_02), update Ollama to run the MedGemma judge, and add more notes to the ground truth.
