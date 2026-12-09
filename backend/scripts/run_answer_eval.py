"""Run answerable (Q01–Q35) grounded-answer evaluation against ground truth.

Usage:
    python -m scripts.run_answer_eval
    python -m scripts.run_answer_eval --embedded --output evaluation/answer_results.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

from qdrant_client import QdrantClient

from src.assistant.chat_model import build_assistant_model
from src.assistant.workflow import GroundedAnswerWorkflow
from src.config import PROJECT_ROOT, Settings
from src.evaluation.answer_quality import (
    answerable_question_ids,
    evaluate_retrieval_for_answerable,
    evaluate_workflow_answer,
    load_answer_specs,
    questions_by_id,
)
from src.ingestion.models import DocumentCatalog
from src.retrieval.evaluation import (
    CallerContexts,
    evaluation_as_of,
    ingest_corpus,
    load_corpus,
    load_questions,
    run_questions,
)
from src.retrieval.factory import (
    build_embedder,
    build_qdrant_client,
    build_reranker,
    chunking_config,
    retrieval_config,
)
from src.retrieval.pipeline import EvidenceRetriever, RetrievalRequest
from src.retrieval.qdrant_store import QdrantVectorStore
from src.retrieval.retriever import SecureRetriever
from scripts.run_retrieval_eval import MemoizingReranker
from tests.eval_reference_model import GroundTruthAnswerModel

EVAL_DIR = PROJECT_ROOT / "evaluation"


@dataclass
class QuestionReport:
    question_id: str
    retrieval_violations: list[str]
    answer_violations: list[str]
    workflow_status: str


def _official_split(questions: list) -> tuple[list, list]:
    answerable = [question for question in questions if question.expect == "evidence"]
    refusals = [question for question in questions if question.expect != "evidence"]
    return answerable, refusals


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate grounded answers against ground truth.")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--embedded", action="store_true")
    parser.add_argument(
        "--llm",
        action="store_true",
        help="Score with the configured Groq/Ollama model. Refuses to run if no model is configured.",
    )
    args = parser.parse_args(argv)
    if args.output is None:
        args.output = EVAL_DIR / ("llm_answer_results.json" if args.llm else "answer_results.json")

    os.environ.setdefault("APP_ENV", "development")
    logging.disable(logging.WARNING)

    settings = Settings()  # type: ignore[call-arg]
    embedder = build_embedder(settings)
    reranker = MemoizingReranker(build_reranker(settings))
    client = QdrantClient(":memory:") if args.embedded else build_qdrant_client(settings)
    collection = f"ans_{uuid.uuid4().hex[:10]}"
    store = QdrantVectorStore(
        client,
        collection,
        embedder,
        distance=settings.qdrant_distance,
        timeout_seconds=settings.qdrant_timeout_seconds,
    )
    store.ensure_collection()

    try:
        specs = load_answer_specs(EVAL_DIR / "answers.json")
        questions = load_questions(EVAL_DIR / "questions.json")
        answerable_all, refusals = _official_split(questions)
        if len(answerable_all) != 35 or len(refusals) != 9:
            print(
                "Refusing to score: questions.json must contain 35 answerable and 9 refusal questions.",
                file=sys.stderr,
            )
            return 2
        catalog_map = questions_by_id(questions)
        answerable = [catalog_map[qid] for qid in answerable_question_ids(specs)]
        live_model = None
        if args.llm:
            live_model = build_assistant_model(settings)
            if live_model is None:
                print("No LLM is configured. Set GROQ_API_KEY or LLM_BASE_URL.", file=sys.stderr)
                return 2
        documents = load_corpus(EVAL_DIR / "corpus.json")
        catalog = DocumentCatalog()
        ingest_corpus(documents, catalog, store, chunking_config(settings))
        contexts = CallerContexts({(q.team, q.tenant) for q in answerable})
        pipeline = EvidenceRetriever(
            SecureRetriever(store),
            reranker,
            retrieval_config(settings),
            catalog=catalog,
            today=evaluation_as_of,
        )
        retrieval_results = run_questions(pipeline, contexts, answerable)
        reports: list[QuestionReport] = []
        for entry in retrieval_results:
            spec = specs[entry.question.question_id]
            model = live_model if live_model is not None else GroundTruthAnswerModel(spec)
            workflow = GroundedAnswerWorkflow(pipeline, model)
            auth = contexts.context_for(entry.question.team, entry.question.tenant)
            wf = workflow.run(
                auth, entry.question.query, version_selector=entry.question.selector
            )
            rr = pipeline.retrieve(auth, RetrievalRequest(entry.question.query, entry.question.selector))
            answer_eval = evaluate_workflow_answer(wf, spec, rr.evidence)
            reports.append(
                QuestionReport(
                    entry.question.question_id,
                    evaluate_retrieval_for_answerable(entry),
                    answer_eval.violations,
                    wf.status.value,
                )
            )

        payload = {
            "answerable_count": len(answerable),
            "passed": sum(1 for r in reports if not r.retrieval_violations and not r.answer_violations),
            "reports": [asdict(r) for r in reports],
        }
        args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"wrote {args.output}")
        print(f"passed {payload['passed']}/{payload['answerable_count']}")
        return 0 if payload["passed"] == payload["answerable_count"] else 1
    finally:
        store.delete_collection()


if __name__ == "__main__":
    sys.exit(main())