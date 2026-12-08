"""FastAPI application exposing POST /ask over the shared knowledge service."""

from __future__ import annotations

import logging
from http import HTTPStatus
from typing import Any

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.utils import get_openapi
from pydantic import ValidationError
from starlette.responses import JSONResponse

from src.api.middleware import REQUEST_ID_HEADER, RequestContextMiddleware, RequestLimitsMiddleware
from src.api.schemas import AskRequest, AskResponse, ErrorResponse, ask_question_max_length
from src.application.wiring import build_knowledge_assistant_service
from src.assistant.chat_model import llm_configured
from src.assistant.service import ApiResponse, KnowledgeAssistantService
from src.config import Settings, load_settings
logger = logging.getLogger(__name__)

ASK_PATH = "/ask"
HEALTH_PATH = "/health"


def create_app(
    settings: Settings | None = None,
    service: KnowledgeAssistantService | None = None,
) -> FastAPI:
    if settings is None:
        settings = (
            Settings(_env_file=None, app_env="development")  # type: ignore[call-arg]
            if service is not None
            else load_settings()
        )
    if service is None:
        service = build_knowledge_assistant_service(
            settings, enable_workflow=llm_configured(settings)
        )

    app = FastAPI(
        title=settings.app_name,
        description=(
            "Secure Knowledge Assistant API. All endpoints require `Authorization: Bearer <api-key>`. "
            "Team and tenant context are derived only from the validated API key record."
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )
    app.state.settings = settings
    app.state.service = service

    app.add_middleware(RequestContextMiddleware)
    app.add_middleware(
        RequestLimitsMiddleware,
        max_bytes=settings.api_max_request_bytes,
        json_paths=frozenset({ASK_PATH}),
    )
    cors_origins = _parse_cors_origins(settings.api_cors_origins)
    if cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cors_origins,
            allow_credentials=False,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["Authorization", "Content-Type", REQUEST_ID_HEADER],
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=HTTPStatus.UNPROCESSABLE_ENTITY,
            content={
                "error": "Invalid request.",
                "request_id": _request_id(request),
            },
        )

    @app.exception_handler(Exception)
    async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled API error", exc_info=exc)
        return JSONResponse(
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            content={"error": "Internal error.", "request_id": _request_id(request)},
        )

    @app.get(
        HEALTH_PATH,
        summary="Liveness and readiness",
        description="Unauthenticated health check for load balancers and container orchestration.",
        tags=["operations"],
    )
    def health() -> dict[str, str]:
        return {"status": "ok", "service": settings.app_name}

    @app.post(
        ASK_PATH,
        response_model=AskResponse,
        responses={
            400: {"model": ErrorResponse},
            401: {"model": ErrorResponse},
            403: {"model": ErrorResponse},
            413: {"model": ErrorResponse},
            415: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
            429: {"model": ErrorResponse},
            500: {"model": ErrorResponse},
            503: {"model": ErrorResponse},
        },
        summary="Ask a grounded question",
        description=(
            "Returns an answer with citations when sufficient authorized evidence exists; "
            "otherwise returns a standardized refusal (`refusal_status` other than `none`). "
            "Unsupported answers do not echo restricted document text."
        ),
    )
    def ask(
        payload: AskRequest,
        request: Request,
        assistant: KnowledgeAssistantService = Depends(_get_service),
    ) -> JSONResponse:
        question_max = ask_question_max_length(app.state.settings)
        if len(payload.question) > question_max:
            return JSONResponse(
                status_code=HTTPStatus.BAD_REQUEST,
                content={"error": "Invalid request.", "request_id": _request_id(request)},
            )
        result = assistant.ask(
            _http_headers(request),
            payload.model_dump(exclude_none=True),
        )
        return _to_json_response(request, result)

    def custom_openapi() -> dict[str, Any]:
        if app.openapi_schema:
            return app.openapi_schema
        schema = get_openapi(
            title=app.title,
            version=app.version,
            description=app.description,
            routes=app.routes,
        )
        schema.setdefault("components", {}).setdefault("securitySchemes", {})[
            "BearerAuth"
        ] = {
            "type": "http",
            "scheme": "bearer",
            "bearerFormat": "API key",
            "description": (
                "Use `Authorization: Bearer ska_<key_id>_<secret>`. "
                "Generate keys with `python -m scripts.generate_api_key`."
            ),
        }
        schema["security"] = [{"BearerAuth": []}]
        app.openapi_schema = schema
        return app.openapi_schema

    app.openapi = custom_openapi  # type: ignore[method-assign]
    return app


def _parse_cors_origins(value: str) -> list[str]:
    return [origin.strip() for origin in value.split(",") if origin.strip()]


def _get_service(request: Request) -> KnowledgeAssistantService:
    return request.app.state.service


def _http_headers(request: Request) -> dict[str, str]:
    return {key: value for key, value in request.headers.items()}


def _request_id(request: Request) -> str:
    return getattr(request.state, "request_id", "")


def _to_json_response(request: Request, result: ApiResponse) -> JSONResponse:
    request_id = _request_id(request)
    if result.status_code == HTTPStatus.OK:
        body = dict(result.body)
        body["request_id"] = request_id
        try:
            AskResponse.model_validate(body)
        except ValidationError:
            logger.exception("Response schema validation failed")
            return JSONResponse(
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
                content={"error": "Internal error.", "request_id": request_id},
            )
        return JSONResponse(status_code=result.status_code, content=body, headers=result.headers)
    content = dict(result.body)
    content.setdefault("request_id", request_id)
    headers = dict(result.headers)
    headers.setdefault(REQUEST_ID_HEADER, request_id)
    return JSONResponse(status_code=result.status_code, content=content, headers=headers)

