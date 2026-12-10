"""Compare handbook chunking: ### subsections (production) vs ## chapters only.

Uses temporary in-memory Qdrant collections (does not modify ``assignment_chunks``).

Usage:
    python -m scripts.run_handbook_chunking_experiment
    python -m scripts.run_handbook_chunking_experiment --output data/processed/handbook_chunking_report.json
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

from qdrant_client import QdrantClient

from src.assistant.workflow import GroundedAnswerWorkflow
from src.config import PROJECT_ROOT, load_settings
from src.evaluation.answer_quality import (
    evaluate_workflow_answer,
    load_answer_specs,
    questions_by_id,
)
from src.ingestion.ingest import ingest_document
from src.ingestion.markdown_source import load_assignment_markdown
from src.ingestion.models import DocumentCatalog
from src.retrieval.evaluation import CallerContexts, load_questions
from src.retrieval.factory import build_embedder, build_reranker, chunking_config, retrieval_config
from src.retrieval.pipeline import EvidenceRetriever, RetrievalRequest
from src.retrieval.qdrant_store import QdrantVectorStore
from src.retrieval.retriever import SecureRetriever
from src.security.policy import Team
from tests.eval_reference_model import GroundTruthAnswerModel

ASSIGN_DIR = PROJECT_ROOT / "evaluation" / "assignment"
SOURCE_DIR = PROJECT_ROOT / "data" / "source"
AS_OF = date(2026, 6, 15)

PRECISION_PROBES: tuple[tuple[str, str, str], ...] = (
    (
        "notice_after_probation",
        "What is the notice period after probation for a non-manager?",
        "3-6-notice-periods",
    ),
    (
        "probation_length",
        "How long is probation for a new employee who is not a manager?",
        "3-5-probation",
    ),
    (
        "post_incident_review",
        "How soon must a written post-incident review be completed after a Severity 1 incident?",
        "19-8-after-the-incident",
    ),
    (
        "equipment_return",
        "How many working days do I have to return company equipment after my last day?",
        "9-7-returning-equipment",
    ),
    (
        "lost_laptop",
        "How fast must I report a lost laptop?",
        "26-3-security-and-safety",
    ),
    (
        "accident_reporting",
        "How soon must I report an accident or near miss at the office?",
        "10-6-reporting-accidents-and-near-misses",
    ),
)

HANDBOOK_QUESTION_IDS = tuple(f"q{index:02d}" for index in range(15, 36))


@dataclass(frozen=True)
class ProbeResult:
    probe_id: str
    expected_section_id: str
    hit_at_5: bool
    hit_at_1: bool
    top_section_id: str | None


@dataclass(frozen=True)
class ModeMetrics:
    mode: str
    subsections: bool
    indexed_points: int
    precision_probe_hit_at_5: int
    precision_probe_hit_at_1: int
    precision_probes: tuple[ProbeResult, ...]
    handbook_questions: int
    handbook_hit_at_5: float
    handbook_hit_at_1: float
    handbook_ground_truth_workflow_pass_rate: float


def _unique_sections_in_order(evidence, *, limit: int) -> list[str]:
    seen: set[tuple[str, int, str]] = set()
    sections: list[str] = []
    for item in evidence:
        key = (item.document_id, item.version, item.section_id)
        if key in seen:
            continue
        seen.add(key)
        sections.append(item.section_id)
        if len(sections) >= limit:
            break
    return sections


def _section_in_top(evidence, section_id: str, k: int) -> bool:
    return section_id in _unique_sections_in_order(evidence, limit=k)


def _primary_expected_section(spec) -> str | None:
    if not spec.required_citations:
        return None
    return spec.required_citations[0].section_id


def _evaluate_mode(
    *,
    mode: str,
    subsections: bool,
    settings,
    questions,
    specs,
) -> ModeMetrics:
    embedder = build_embedder(settings)
    reranker = build_reranker(settings)
    client = QdrantClient(":memory:")
    collection = f"chunking_{mode}_{uuid.uuid4().hex[:10]}"
    store = QdrantVectorStore(client, collection, embedder)
    store.ensure_collection()
    catalog = DocumentCatalog()
    report = load_assignment_markdown(SOURCE_DIR, subsections=subsections)
    chunking = chunking_config(settings)
    for raw in report.accepted_documents:
        ingest_document(raw, catalog, store, chunking)
    indexed_points = store.count()

    callers = CallerContexts([(Team.HR, "acme"), (Team.FINANCE, "acme"), (Team.GENERAL, "acme")])
    pipeline = EvidenceRetriever(
        SecureRetriever(store),
        reranker,
        retrieval_config(settings),
        catalog=catalog,
        today=lambda: AS_OF,
    )
    auth = callers.context_for(Team.GENERAL, "acme")

    probe_results: list[ProbeResult] = []
    hit5_probes = 0
    hit1_probes = 0
    for probe_id, query, expected in PRECISION_PROBES:
        evidence = pipeline.retrieve(auth, RetrievalRequest(query)).evidence
        hit5 = _section_in_top(evidence, expected, 5)
        hit1 = _section_in_top(evidence, expected, 1)
        hit5_probes += int(hit5)
        hit1_probes += int(hit1)
        top = evidence[0].section_id if evidence else None
        probe_results.append(
            ProbeResult(probe_id, expected, hit5, hit1, top)
        )

    by_id = questions_by_id(questions)
    handbook_total = 0
    hb_hit5 = 0
    hb_hit1 = 0
    workflow_pass = 0

    for qid in HANDBOOK_QUESTION_IDS:
        question = by_id[qid]
        spec = specs[qid]
        expected_section = _primary_expected_section(spec)
        if expected_section is None:
            continue
        handbook_total += 1
        ctx = callers.context_for(question.team, question.tenant)
        retrieval = pipeline.retrieve(ctx, RetrievalRequest(question.query, question.selector))
        evidence = retrieval.evidence
        if _section_in_top(evidence, expected_section, 5):
            hb_hit5 += 1
        if _section_in_top(evidence, expected_section, 1):
            hb_hit1 += 1
        workflow = GroundedAnswerWorkflow(pipeline, GroundTruthAnswerModel(spec))
        answer = workflow.run(ctx, question.query)
        if evaluate_workflow_answer(answer, spec, evidence).passed:
            workflow_pass += 1

    store.delete_collection()
    client.close()

    return ModeMetrics(
        mode=mode,
        subsections=subsections,
        indexed_points=indexed_points,
        precision_probe_hit_at_5=hit5_probes,
        precision_probe_hit_at_1=hit1_probes,
        precision_probes=tuple(probe_results),
        handbook_questions=handbook_total,
        handbook_hit_at_5=hb_hit5 / handbook_total if handbook_total else 0.0,
        handbook_hit_at_1=hb_hit1 / handbook_total if handbook_total else 0.0,
        handbook_ground_truth_workflow_pass_rate=workflow_pass / handbook_total if handbook_total else 0.0,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Handbook chunking comparison on assignment corpus.")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "handbook_chunking_report.json",
    )
    args = parser.parse_args(argv)

    settings = load_settings()
    questions = load_questions(ASSIGN_DIR / "questions.json")
    specs = load_answer_specs(ASSIGN_DIR / "answers.json")

    subsection_mode = _evaluate_mode(
        mode="subsections", subsections=True, settings=settings, questions=questions, specs=specs
    )
    chapter_mode = _evaluate_mode(
        mode="chapters", subsections=False, settings=settings, questions=questions, specs=specs
    )

    report = {
        "as_of_date": AS_OF.isoformat(),
        "corpus": str(SOURCE_DIR.relative_to(PROJECT_ROOT)),
        "modes": [asdict(subsection_mode), asdict(chapter_mode)],
        "notes": [
            "subsections=True matches production ingestion (### numbered handbook sections).",
            "chapters=True uses ## chapter-level sections only (chunking experiment).",
            "handbook_ground_truth_workflow_pass_rate uses GroundTruthAnswerModel, not Groq/Ollama.",
        ],
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    for mode in (subsection_mode, chapter_mode):
        print(
            f"{mode.mode}: probes Hit@5={mode.precision_probe_hit_at_5}/6 "
            f"Hit@1={mode.precision_probe_hit_at_1}/6 | "
            f"Q15–Q35 Hit@5={mode.handbook_hit_at_5:.3f} Hit@1={mode.handbook_hit_at_1:.3f} "
            f"GT workflow={mode.handbook_ground_truth_workflow_pass_rate:.3f}"
        )
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())