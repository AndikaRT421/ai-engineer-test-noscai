"""Check the extractions against the original notes and the ground truth files.

Run: uv run evaluate.py             (German and English)
     uv run evaluate.py --lang en   (only English)

The automatic checks decide pass/fail. The LLM judge (JUDGE_MODEL in .env) is only advice.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, ValidationError
from extract import numbers
from llm import ask_json
from schema import Extraction

JUDGE_MODEL = os.getenv("JUDGE_MODEL", "")
JUDGE_PROMPT = """You review data that was extracted from a German clinical note.
List every value in the EXTRACTION that the NOTE does not support (invented dose, date, diagnosis,
medication, symptom or action). A correct translation of the note counts as supported.
verdict = "pass" if the list is empty, else "fail"."""

class Verdict(BaseModel):
    unsupported_items: list[str]
    verdict: Literal["pass", "fail"]

def find(meds: list[dict], names: list[str]) -> list[dict]:
    """The extracted medications whose name contains one of the expected names."""
    return [m for m in meds if any(n.lower() in m["name"].lower() for n in names)]

def status_ok(meds: list[dict], expected: dict) -> bool:
    return any(m["status"] in expected["status"] for m in find(meds, expected["names"]))

def dose_ok(meds: list[dict], expected: dict) -> bool:
    for m in find(meds, expected["names"]):
        if expected["dose"] is None and m["dose"] is None:
            return True
        if expected["dose"] and m["dose"] and numbers(expected["dose"]) <= numbers(m["dose"]):
            return True
    return False

def check_note(note: str, result: dict, truth: dict) -> dict[str, bool]:
    """The automatic checks for one note. True = pass."""
    try:
        Extraction.model_validate({k: v for k, v in result.items() if k != "id"})
    except ValidationError:
        return {"schema_valid": False}

    meds, expected = result["medications"], truth["medications"]
    all_text = " ".join(
        result["symptoms"] + result["allergies_or_warnings"] + result["follow_up_actions"]
        + result["uncertainty_flags"] + [m["dose"] or "" for m in meds]
    )
    expected_names = [n for e in expected for n in e["names"]]
    return {
        "schema_valid": True,
        "no_invented_numbers": numbers(all_text) <= numbers(note),  # doses, dates, values
        "no_invented_medications": all(find([m], expected_names) for m in meds),
        "all_medications_found": all(find(meds, e["names"]) for e in expected),
        "medication_status_correct": all(status_ok(meds, e) for e in expected),
        "dose_correct": all(dose_ok(meds, e) for e in expected),  # includes "unclear dose is null"
        "uncertainty_flagged": bool(result["uncertainty_flags"]) or not truth["needs_uncertainty_flag"],
        "key_terms_mentioned": all(
            any(alt in " ".join(result[field]).lower() for alt in term.split("|"))
            for field, terms in truth["must_mention"].items()
            for term in terms
        ),
    }

def judge(note: str, result: dict) -> Verdict:
    user = f"NOTE:\n{note}\n\nEXTRACTION:\n{json.dumps(result, ensure_ascii=False, indent=2)}"
    text, _, _ = ask_json(JUDGE_PROMPT, user, Verdict.model_json_schema(), JUDGE_MODEL)
    return Verdict.model_validate_json(text)

def evaluate(lang: str) -> bool:
    notes = {n["id"]: n["text"] for n in json.loads(Path("data/clinical_notes.json").read_text(encoding="utf-8"))}
    truth = json.loads(Path(f"data/ground_truth_{lang}.json").read_text(encoding="utf-8"))
    results = json.loads(Path(f"output/extractions_{lang}.json").read_text(encoding="utf-8"))

    print(f"\n################ {lang.upper()} ################")
    passed = total = status_right = status_total = 0
    use_judge = bool(JUDGE_MODEL)
    for result in results:
        note, expected = notes[result["id"]], truth[result["id"]]
        checks = check_note(note, result, expected)
        passed, total = passed + sum(checks.values()), total + len(checks)
        status_right += sum(status_ok(result["medications"], e) for e in expected["medications"])
        status_total += len(expected["medications"])

        print(f"\n=== {result['id']}: {sum(checks.values())}/{len(checks)} passed")
        print(f"  note: {expected['note']}")
        for name, ok in checks.items():
            print(f"  [{'PASS' if ok else 'FAIL'}] {name}")

        if use_judge:
            try:
                verdict = judge(note, result)
                print(f"  [JUDGE {verdict.verdict.upper()}] (advice only)")
                for item in verdict.unsupported_items:
                    print(f"      unsupported: {item}")
            except Exception as err:  # the judge is optional: report the problem and continue without it
                print(f"  [JUDGE ERROR] {err} - judge turned off for this run")
                use_judge = False

    print(f"\n=== SUMMARY {lang.upper()}: {passed}/{total} checks passed, "
          f"medication status accuracy {status_right}/{status_total}")
    return passed == total

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", choices=["de", "en", "both"], default="both")
    lang_arg = parser.parse_args().lang
    langs = ["de", "en"] if lang_arg == "both" else [lang_arg]

    if JUDGE_MODEL:
        print(f"LLM judge: {JUDGE_MODEL} (advice only, does not change pass/fail)")
    results = [evaluate(lang) for lang in langs]
    sys.exit(0 if all(results) else 1)

if __name__ == "__main__":
    main()
