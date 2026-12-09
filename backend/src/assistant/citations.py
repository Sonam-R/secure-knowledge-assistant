"""Citation validation for model-generated answers.

Convention: the model is shown N evidence passages in a fixed order and cites them as `[1]`,
`[2]`, ... (several in one bracket, such as `[1, 2]`, are also accepted). The model's output is
untrusted, so a citation counts only if it points at one of the N passages that were actually
retrieved for this request. A cited number outside 1..N, or an answer with no citation at all,
is invalid. The check is purely structural and deterministic: it never consults the model.
"""

import re
from dataclasses import dataclass

# A bracket containing only digits, commas and spaces looks like a citation and is checked.
_CITATION_PATTERN = re.compile(r"\[\s*(\d[\d\s,]*)\]")
# Models often emit full-width brackets despite the prompt; normalize before validating.
_FULLWIDTH_CITATION_PATTERN = re.compile(r"【\s*(\d[\d\s,]*)\s*】")
_NUMBER_PATTERN = re.compile(r"\d+")


def normalize_answer_citations(answer: str) -> str:
    """Map common LLM citation markers onto the canonical `[N]` form."""

    def _to_ascii(match: re.Match[str]) -> str:
        return f"[{match.group(1).strip()}]"

    return _FULLWIDTH_CITATION_PATTERN.sub(_to_ascii, answer)


@dataclass(frozen=True)
class CitationCheck:
    cited: tuple[int, ...]  # distinct valid markers, ascending
    errors: tuple[str, ...]  # fixed codes; never contain answer text

    @property
    def valid(self) -> bool:
        return not self.errors


def check_citations(answer: str, evidence_count: int) -> CitationCheck:
    """Validate every citation marker in `answer` against `evidence_count` passages."""
    answer = normalize_answer_citations(answer)
    if not answer.strip():
        return CitationCheck((), ("empty_answer",))
    markers = [
        int(number)
        for match in _CITATION_PATTERN.finditer(answer)
        for number in _NUMBER_PATTERN.findall(match.group(1))
    ]
    if not markers:
        return CitationCheck((), ("no_citations",))
    errors: list[str] = []
    if any(not 1 <= marker <= evidence_count for marker in markers):
        errors.append("unknown_citation")
    valid_markers = tuple(sorted({m for m in markers if 1 <= m <= evidence_count}))
    return CitationCheck(valid_markers, tuple(errors))
