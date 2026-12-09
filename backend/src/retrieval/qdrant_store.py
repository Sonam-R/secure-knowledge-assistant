"""Qdrant implementation of the `VectorStore` contract.

Authorization is expressed as a NATIVE Qdrant filter (classification, tenant, lifecycle) that is
part of the similarity query itself. Qdrant evaluates it while searching, so unauthorized points
are never scored, returned, or sent to the reranker; nothing is filtered after the fact.

Business logic depends on the `VectorStore` protocol, not on Qdrant. Only this module imports
`qdrant_client`.
"""

import math
import uuid
from collections.abc import Mapping
from typing import cast

from qdrant_client import QdrantClient, models

from src.ingestion.models import DocumentStatus
from src.retrieval.embeddings import Embedder
from src.retrieval.vector_store import (
    CLASSIFICATION_METADATA_KEY,
    DOCUMENT_ID_PAYLOAD_KEY,
    EFFECTIVE_METADATA_KEY,
    EXPIRES_METADATA_KEY,
    SECTION_ID_PAYLOAD_KEY,
    STATUS_METADATA_KEY,
    TENANT_METADATA_KEY,
    VERSION_METADATA_KEY,
    IndexedSection,
    LifecycleFilter,
    RetrievalFilter,
)

TEXT_PAYLOAD_KEY = "text"
CHUNK_ID_PAYLOAD_KEY = "chunk_id"
EMBEDDING_MODEL_PAYLOAD_KEY = "embedding_model"
_RESERVED_KEYS = frozenset(
    {
        TEXT_PAYLOAD_KEY,
        CHUNK_ID_PAYLOAD_KEY,
        EMBEDDING_MODEL_PAYLOAD_KEY,
        DOCUMENT_ID_PAYLOAD_KEY,
        SECTION_ID_PAYLOAD_KEY,
    }
)
_POINT_NAMESPACE = uuid.UUID("5b0f3b2e-8c1d-4b6a-9f5e-2d7a1c4e9a10")

_DISTANCES: Mapping[str, models.Distance] = {
    "cosine": models.Distance.COSINE,
    "dot": models.Distance.DOT,
    "euclid": models.Distance.EUCLID,
}

# Fields that are filtered on every query; each gets a payload index on a real server.
_KEYWORD_INDEXES = (
    DOCUMENT_ID_PAYLOAD_KEY,
    CLASSIFICATION_METADATA_KEY,
    TENANT_METADATA_KEY,
    STATUS_METADATA_KEY,
)
_INTEGER_INDEXES = (VERSION_METADATA_KEY, EFFECTIVE_METADATA_KEY, EXPIRES_METADATA_KEY)


class VectorStoreError(RuntimeError):
    """The vector store is unavailable, misconfigured, or returned unusable data."""


def point_id_for(chunk_id: str) -> str:
    """Deterministic point ID, so re-ingesting a chunk overwrites instead of duplicating."""
    return str(uuid.uuid5(_POINT_NAMESPACE, chunk_id))


def _match(key: str, value: str | int) -> models.FieldCondition:
    return models.FieldCondition(key=key, match=models.MatchValue(value=value))


def _lifecycle_conditions(lifecycle: LifecycleFilter) -> list[models.Condition]:
    conditions: list[models.Condition] = [
        models.FieldCondition(
            key=STATUS_METADATA_KEY,
            match=models.MatchAny(any=sorted(status.value for status in lifecycle.statuses)),
        ),
        # Unversioned chunks carry a null version and therefore never match a lifecycle query.
        models.FieldCondition(key=VERSION_METADATA_KEY, range=models.Range(gte=1)),
    ]
    if lifecycle.document_id is not None:
        conditions.append(_match(DOCUMENT_ID_PAYLOAD_KEY, lifecycle.document_id))
    if lifecycle.version is not None:
        conditions.append(_match(VERSION_METADATA_KEY, lifecycle.version))
    if lifecycle.apply_date_window:
        today = lifecycle.as_of.toordinal()
        conditions.append(
            models.FieldCondition(key=EFFECTIVE_METADATA_KEY, range=models.Range(lte=today))
        )
        conditions.append(
            models.Filter(
                should=[
                    models.IsNullCondition(is_null=models.PayloadField(key=EXPIRES_METADATA_KEY)),
                    models.FieldCondition(key=EXPIRES_METADATA_KEY, range=models.Range(gt=today)),
                ]
            )
        )
    return conditions


def build_qdrant_filter(metadata_filter: RetrievalFilter) -> models.Filter:
    """Translate the mandatory RetrievalFilter into a native Qdrant filter (all conditions ANDed).

    An empty classification set is rejected: an empty `MatchAny` would be ambiguous, and the
    caller has no authorized content to search anyway.
    """
    if not isinstance(metadata_filter, RetrievalFilter):
        raise TypeError("a RetrievalFilter is required")
    if not metadata_filter.allowed_classifications:
        raise ValueError("allowed_classifications must not be empty")
    must: list[models.Condition] = [
        models.FieldCondition(
            key=CLASSIFICATION_METADATA_KEY,
            match=models.MatchAny(
                any=sorted(item.value for item in metadata_filter.allowed_classifications)
            ),
        )
    ]
    if metadata_filter.tenant_id is not None:
        must.append(_match(TENANT_METADATA_KEY, metadata_filter.tenant_id))
    if metadata_filter.lifecycle is not None:
        must.extend(_lifecycle_conditions(metadata_filter.lifecycle))
    return models.Filter(must=must)


def _document_selector(document_id: str, version: int | None) -> models.Filter:
    must: list[models.Condition] = [_match(DOCUMENT_ID_PAYLOAD_KEY, document_id)]
    if version is not None:
        must.append(_match(VERSION_METADATA_KEY, version))
    return models.Filter(must=must)


class QdrantVectorStore:
    """`VectorStore` backed by one Qdrant collection (server or embedded local mode)."""

    supports_metadata_filter: bool = True

    def __init__(
        self,
        client: QdrantClient,
        collection: str,
        embedder: Embedder,
        *,
        distance: str = "cosine",
        timeout_seconds: float = 10.0,
    ) -> None:
        if distance not in _DISTANCES:
            raise ValueError("unsupported distance metric")
        self._client = client
        self._collection = collection
        self._embedder = embedder
        self._distance = _DISTANCES[distance]
        self._timeout = max(1, math.ceil(timeout_seconds))

    # ----- collection management -------------------------------------------------------------

    def ensure_collection(self) -> None:
        """Create the collection and payload indexes if missing; validate it if present.

        A dimension or distance mismatch means vectors from another model would be mixed
        in, so it raises instead of continuing.
        """
        try:
            if not self._client.collection_exists(self._collection):
                self._client.create_collection(
                    collection_name=self._collection,
                    vectors_config=models.VectorParams(
                        size=self._embedder.dimension, distance=self._distance
                    ),
                    timeout=self._timeout,
                )
            info = self._client.get_collection(self._collection)
            vectors = info.config.params.vectors
            if not isinstance(vectors, models.VectorParams):
                raise VectorStoreError("collection must use a single unnamed vector")
            if vectors.size != self._embedder.dimension or vectors.distance != self._distance:
                raise VectorStoreError("collection vector settings do not match the embedder")
            for key in _KEYWORD_INDEXES:
                self._client.create_payload_index(
                    self._collection, key, field_schema=models.PayloadSchemaType.KEYWORD
                )
            for key in _INTEGER_INDEXES:
                self._client.create_payload_index(
                    self._collection, key, field_schema=models.PayloadSchemaType.INTEGER
                )
        except VectorStoreError:
            raise
        except Exception as error:
            raise VectorStoreError("could not prepare the vector collection") from error

    def delete_collection(self) -> None:
        try:
            self._client.delete_collection(self._collection)
        except Exception as error:
            raise VectorStoreError("could not delete the vector collection") from error

    def count(self) -> int:
        try:
            return self._client.count(self._collection, exact=True).count
        except Exception as error:
            raise VectorStoreError("vector store request failed") from error

    def sample_document_ids(self, limit: int = 512) -> set[str]:
        """Distinct document_id values from a scroll sample (alignment / drift checks)."""
        try:
            points, _ = self._client.scroll(
                self._collection,
                limit=limit,
                with_payload=[DOCUMENT_ID_PAYLOAD_KEY],
            )
        except Exception as error:
            raise VectorStoreError("vector store request failed") from error
        ids: set[str] = set()
        for point in points:
            if not point.payload:
                continue
            raw = point.payload.get(DOCUMENT_ID_PAYLOAD_KEY)
            if isinstance(raw, str) and raw:
                ids.add(raw)
        return ids

    def sample_tenant_ids(self, limit: int = 512) -> set[str]:
        """Distinct tenant_id values from a scroll sample (catalog alignment)."""
        try:
            points, _ = self._client.scroll(
                self._collection,
                limit=limit,
                with_payload=[TENANT_METADATA_KEY],
            )
        except Exception as error:
            raise VectorStoreError("vector store request failed") from error
        tenants: set[str] = set()
        for point in points:
            if not point.payload:
                continue
            raw = point.payload.get(TENANT_METADATA_KEY)
            if isinstance(raw, str) and raw:
                tenants.add(raw)
        return tenants

    # ----- VectorStore contract ----------------------------------------------------------------

    def add_sections(self, sections: list[IndexedSection]) -> None:
        if not sections:
            return
        if any(not section.chunk_id for section in sections):
            raise ValueError("every indexed chunk needs a chunk_id")
        # Documents and queries share one embedder and one preprocessing function.
        vectors = self._embedder.embed_documents([section.text for section in sections])
        points = [
            models.PointStruct(
                id=point_id_for(section.chunk_id),
                vector=vector,
                payload={
                    **{k: v for k, v in section.metadata.items() if k not in _RESERVED_KEYS},
                    DOCUMENT_ID_PAYLOAD_KEY: section.document_id,
                    SECTION_ID_PAYLOAD_KEY: section.section_id,
                    CHUNK_ID_PAYLOAD_KEY: section.chunk_id,
                    TEXT_PAYLOAD_KEY: section.text,
                    EMBEDDING_MODEL_PAYLOAD_KEY: self._embedder.model_id,
                },
            )
            for section, vector in zip(sections, vectors, strict=True)
        ]
        try:
            self._client.upsert(self._collection, points=points, wait=True, timeout=self._timeout)
        except Exception as error:
            raise VectorStoreError("vector store request failed") from error

    def remove_document(self, document_id: str, version: int | None = None) -> None:
        try:
            self._client.delete(
                self._collection,
                points_selector=models.FilterSelector(
                    filter=_document_selector(document_id, version)
                ),
                wait=True,
                timeout=self._timeout,
            )
        except Exception as error:
            raise VectorStoreError("vector store request failed") from error

    def update_document_status(
        self, document_id: str, version: int, status: DocumentStatus
    ) -> None:
        try:
            self._client.set_payload(
                self._collection,
                payload={STATUS_METADATA_KEY: status.value},
                points=_document_selector(document_id, version),
                wait=True,
            )
        except Exception as error:
            raise VectorStoreError("vector store request failed") from error

    def search(
        self, query: str, metadata_filter: RetrievalFilter, top_k: int
    ) -> list[IndexedSection]:
        query_filter = build_qdrant_filter(metadata_filter)
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        vector = self._embedder.embed_query(query)
        try:
            response = self._client.query_points(
                self._collection,
                query=vector,
                query_filter=query_filter,
                limit=top_k,
                with_payload=True,
                timeout=self._timeout,
            )
        except Exception as error:
            raise VectorStoreError("vector store request failed") from error
        return [self._to_section(point.payload, point.score) for point in response.points]

    @staticmethod
    def _to_section(payload: Mapping[str, object] | None, score: float) -> IndexedSection:
        if payload is None:
            raise VectorStoreError("point without payload")
        document_id = payload.get(DOCUMENT_ID_PAYLOAD_KEY)
        section_id = payload.get(SECTION_ID_PAYLOAD_KEY)
        text = payload.get(TEXT_PAYLOAD_KEY)
        chunk_id = payload.get(CHUNK_ID_PAYLOAD_KEY)
        if not all(isinstance(v, str) for v in (document_id, section_id, text, chunk_id)):
            raise VectorStoreError("point payload is malformed")
        metadata = {k: v for k, v in payload.items() if k not in _RESERVED_KEYS}
        return IndexedSection(
            document_id=cast(str, document_id),
            section_id=cast(str, section_id),
            text=cast(str, text),
            metadata=metadata,
            chunk_id=cast(str, chunk_id),
            score=float(score),
        )


def embedding_models_in_use(client: QdrantClient, collection: str, sample: int = 50) -> set[str]:
    """Distinct embedding models recorded on a sample of stored points (drift detection)."""
    points, _ = client.scroll(collection, limit=sample, with_payload=[EMBEDDING_MODEL_PAYLOAD_KEY])
    return {
        str(point.payload[EMBEDDING_MODEL_PAYLOAD_KEY])
        for point in points
        if point.payload and EMBEDDING_MODEL_PAYLOAD_KEY in point.payload
    }


__all__ = [
    "QdrantVectorStore",
    "VectorStoreError",
    "build_qdrant_filter",
    "embedding_models_in_use",
    "point_id_for",
]
