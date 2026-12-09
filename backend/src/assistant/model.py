"""The LLM boundary.

The model is a text-in/text-out collaborator. It receives ONLY data that has already been
authorized (passages and tool results) and can return only strings and *proposed* tool calls.
There is no parameter through which it can set a team, classification, filter or auth context.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from src.retrieval.tools import ToolCall


@dataclass(frozen=True)
class Message:
    role: str  # "user" or "assistant"
    content: str


@dataclass(frozen=True)
class ContextPassage:
    document_id: str
    section_id: str
    title: str
    text: str
    version: int | None = None  # set when the passage came from version-aware retrieval


class AssistantModel(Protocol):
    def rewrite_query(self, question: str, attempt: int) -> str:
        """Return a reworded search query. Output is untrusted and re-validated."""
        ...

    def propose_tool_calls(
        self, question: str, passages: Sequence[ContextPassage]
    ) -> Sequence[ToolCall]:
        """Return tool calls the model WANTS. The server decides whether and how they run."""
        ...

    def generate_answer(
        self,
        question: str,
        history: Sequence[Message],
        passages: Sequence[ContextPassage],
        tool_results: Sequence[str],
        *,
        repair_hint: str | None = None,
    ) -> str: ...
