"""Word-window chunking with overlap.

Chunks never cross a section boundary, so every chunk keeps an exact (document, section)
identity. Words are whitespace-delimited, which also works for most multilingual text.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ChunkingConfig:
    max_words: int = 180
    overlap_words: int = 30

    def __post_init__(self) -> None:
        if self.max_words < 1 or not 0 <= self.overlap_words < self.max_words:
            raise ValueError("require max_words >= 1 and 0 <= overlap_words < max_words")


def chunk_text(text: str, config: ChunkingConfig) -> list[str]:
    """Split text into overlapping windows of at most `max_words` words. Empty text -> []."""
    words = text.split()
    if not words:
        return []
    if len(words) <= config.max_words:
        return [" ".join(words)]
    step = config.max_words - config.overlap_words
    chunks: list[str] = []
    for start in range(0, len(words), step):
        window = words[start : start + config.max_words]
        chunks.append(" ".join(window))
        if start + config.max_words >= len(words):
            break
    return chunks
