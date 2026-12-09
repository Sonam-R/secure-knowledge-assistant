"""Write evaluation/assignment/questions.json and answers.json from spec.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import importlib.util

from src.config import PROJECT_ROOT


def _spec_module():
    path = PROJECT_ROOT / "evaluation" / "assignment" / "spec.py"
    spec = importlib.util.spec_from_file_location("assignment_spec", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

OUT = PROJECT_ROOT / "evaluation" / "assignment"


def main() -> int:
    mod = _spec_module()
    OUT.mkdir(parents=True, exist_ok=True)
    questions_path = OUT / "questions.json"
    answers_path = OUT / "answers.json"
    questions = mod.assignment_questions()
    questions_path.write_text(
        json.dumps({"questions": questions}, indent=2) + "\n",
        encoding="utf-8",
    )
    answers_path.write_text(
        json.dumps({"answers": mod.assignment_answers()}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {questions_path}")
    print(f"wrote {answers_path}")
    print(f"questions: {len(questions)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())