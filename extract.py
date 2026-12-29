"""Extract a strict JSON structure from each clinical note, in German and in English.

Run: uv run extract.py             ->  output/extractions_de.json + output/extractions_en.json
     uv run extract.py --lang en   ->  only the English version
"""

import argparse
import json
import os
import re
import time
from pathlib import Path
from pydantic import ValidationError
from llm import ask_json, cost_usd
from schema import Extraction

MODEL = os.getenv("EXTRACT_MODEL", "qwen3:8b")
MAX_TRIES = 3

LANGUAGE_RULE = {
    "de": "Write in German, close to the wording of the note.",
    "en": "Write in English. Translate faithfully. Keep drug names, doses, numbers and dates exactly as in the note.",
}

SYSTEM_PROMPT = """You extract structured data from German clinical notes for a doctor.

RULES
- Use ONLY information written in the note. Never invent doses, dates, frequencies, diagnoses or medications.
- {language_rule}
- Anything missing, illegible, incomplete, suspected ("V.a."), not confirmed ("nicht gesichert"),
  pending (e.g. a letter not yet received) or to be verified goes into uncertainty_flags.

FIELDS
- symptoms: complaints and findings of the patient.
- medications: one item per drug.
  - dose: copy it exactly as written (e.g. "5mg 1-0-0"). null if no dose is written or the dose is unclear.
  - status: "active" = taken now or until now; "stopped" = stopped or paused;
    "prescribed" = newly prescribed in this note; "uncertain" = unclear, only discussed, or must be verified.
- allergies_or_warnings: allergies (also suspected), contraindications, safety warnings.
- follow_up_actions: next steps, check-ups, appointments.
- uncertainty_flags: see RULES. Empty list only if the note is complete and clear."""

def numbers(text: str) -> set[str]:
    """All numbers in a text, e.g. "Ramipril 5mg 1-0-0" -> {"5", "1", "0"}."""
    return set(re.findall(r"\d+(?:\.\d+)?", text.replace(",", ".")))

def check_doses(result: Extraction, note: str) -> Extraction:
    """Grounding: keep a dose only if it is clear and every number in it is written in the note."""
    for med in result.medications:
        if med.dose and ("?" in med.dose or not numbers(med.dose) or not numbers(med.dose) <= numbers(note)):
            med.dose, med.status = None, "uncertain"
            result.uncertainty_flags.append(f"Dose of {med.name} is not clear in the note - doctor must verify.")
    return result

def extract_note(note: str, lang: str) -> tuple[Extraction, int, int]:
    """Ask the LLM and validate the answer with Pydantic. If it is invalid, try again
    with the error message. After MAX_TRIES, return an empty result that asks for manual review."""
    system = SYSTEM_PROMPT.format(language_rule=LANGUAGE_RULE[lang])
    prompt, tokens_in, tokens_out = f"Note:\n{note}", 0, 0
    for _ in range(MAX_TRIES):
        text, t_in, t_out = ask_json(system, prompt, Extraction.model_json_schema(), MODEL)
        tokens_in, tokens_out = tokens_in + t_in, tokens_out + t_out
        try:
            return check_doses(Extraction.model_validate_json(text), note), tokens_in, tokens_out
        except ValidationError as err:
            prompt = f"Note:\n{note}\n\nYour last answer was invalid:\n{err}\nReturn the corrected JSON."

    fallback = Extraction(
        symptoms=[], medications=[], allergies_or_warnings=[], follow_up_actions=[],
        uncertainty_flags=["Automatic extraction failed - manual review needed."],
    )
    return fallback, tokens_in, tokens_out

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", choices=["de", "en", "both"], default="both")
    lang_arg = parser.parse_args().lang
    langs = ["de", "en"] if lang_arg == "both" else [lang_arg]

    notes = json.loads(Path("data/clinical_notes.json").read_text(encoding="utf-8"))
    Path("output").mkdir(exist_ok=True)
    for lang in langs:
        print(f"--- {lang} ({MODEL}) ---")
        results = []
        for note in notes:
            start = time.perf_counter()
            extraction, tokens_in, tokens_out = extract_note(note["text"], lang)
            seconds = time.perf_counter() - start
            print(f"{note['id']}: {seconds:.1f} s, token in: {tokens_in}, token out: {tokens_out}, ~${cost_usd(tokens_in, tokens_out):.5f}")
            results.append({"id": note["id"], **extraction.model_dump()})

        out = Path(f"output/extractions_{lang}.json")
        out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved: {out}\n")

if __name__ == "__main__":
    main()
