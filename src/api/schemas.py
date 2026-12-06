"""OpenAPI-facing request and response models for POST /ask."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.config import Settings


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        ...,
        description="Natural-language question. Must be non-empty after trimming.",
        examples=["How many days of annual leave do employees receive?"],
    )
    conversation_id: str | None = Field(
        default=None,
        description="Optional existing conversation id owned by the caller.",
    )

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be empty")
        return value


class Citation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    marker: int | None = Field(
        default=None, description="1-based citation marker in the answer text, when grounded."
    )
    document_id: str
    title: str
    section_id: str | None = None
    version: int | None = None


class AskResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    answer: str
    citations: list[Citation]
    refusal_status: str = Field(
        description="'none' when answered; otherwise a standardized refusal reason code."
    )
    request_id: str
    conversation_id: str | None = None
    status: Literal["answered", "refused", "error"] | None = Field(
        default=None, description="Grounded workflow status when enabled."
    )
    refusal_reason: str | None = Field(
        default=None, description="Detailed refusal reason when status is refused."
    )


class ErrorResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    error: str
    request_id: str | None = None


def ask_question_max_length(settings: Settings) -> int:
    return settings.api_max_question_length