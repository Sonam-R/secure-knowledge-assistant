"""Test-only model that emits answers aligned with evaluation/answers.json specs."""

from __future__ import annotations

from collections.abc import Sequence

from src.assistant.model import ContextPassage, Message
from src.evaluation.answer_quality import AnswerSpec
from src.retrieval.tools import ToolCall


class GroundTruthAnswerModel:
    """Produces a cited answer containing spec phrases when evidence is present."""

    def __init__(self, spec: AnswerSpec) -> None:
        self._spec = spec

    def rewrite_query(self, question: str, attempt: int) -> str:
        _ = attempt
        return question

    def propose_tool_calls(
        self, question: str, passages: Sequence[ContextPassage]
    ) -> Sequence[ToolCall]:
        _ = (question, passages)
        return ()

    def generate_answer(
        self,
        question: str,
        history: Sequence[Message],
        passages: Sequence[ContextPassage],
        tool_results: Sequence[str],
        *,
        repair_hint: str | None = None,
    ) -> str:
        _ = (question, history, tool_results, repair_hint)
        if not passages:
            return ""
        markers: list[int] = []
        for requirement in self._spec.required_citations:
            for index, passage in enumerate(passages, start=1):
                if passage.document_id != requirement.document_id:
                    continue
                if passage.section_id != requirement.section_id:
                    continue
                if passage.version is not None and passage.version != requirement.version:
                    continue
                markers.append(index)
                break
        if not markers:
            return ""
        body = ". ".join(self._spec.required_phrases[: min(3, len(self._spec.required_phrases))])
        unique = sorted(set(markers))
        cites = "".join(f"[{marker}]" for marker in unique)
        return f"{body} {cites}."