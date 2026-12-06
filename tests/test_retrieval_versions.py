"""Version-aware document tools and catalog lifecycle (no models or vector database needed)."""

import pytest

from src.ingestion.ingest import (
    IngestionError,
    build_document_record,
    ingest_document,
    publish_version,
    set_document_status,
)
from src.ingestion.models import DocumentCatalog, DocumentStatus, DuplicateDocumentError
from src.retrieval.cache import AuthorizedResultCache
from src.retrieval.evaluation import CallerContexts
from src.retrieval.tools import (
    GET_DOCUMENT_SECTION_TOOL,
    DocumentTools,
    ToolCall,
    ToolExecutor,
    section_cache_key,
)
from src.retrieval.vector_store import InMemoryVectorStore
from src.security.errors import InvalidRequestError, ResourceNotFoundError
from src.security.policy import Team
from tests.conftest import EVAL_AS_OF, lifecycle_document

CALLERS = [(team, tenant) for team in Team for tenant in ("acme", "globex")]


@pytest.fixture
def versioned() -> tuple[DocumentTools, CallerContexts, DocumentCatalog, InMemoryVectorStore]:
    catalog, store = DocumentCatalog(), InMemoryVectorStore()
    ingest_document(
        lifecycle_document(version=1, status="superseded", text="Old rule: twenty days."),
        catalog,
        store,
    )
    ingest_document(
        lifecycle_document(
            version=2,
            status="current",
            text="New rule: twenty five days.",
            effective_date="2025-06-01",
        ),
        catalog,
        store,
    )
    ingest_document(
        lifecycle_document(
            version=3, status="draft", text="Draft rule: thirty days.", effective_date="2026-09-01"
        ),
        catalog,
        store,
    )
    ingest_document(
        lifecycle_document(document_id="hr-doc", classification="hr", text="HR only."),
        catalog,
        store,
    )
    ingest_document(
        lifecycle_document(document_id="expired-doc", expires_date="2025-12-31", text="Expired."),
        catalog,
        store,
    )
    return DocumentTools(catalog, today=lambda: EVAL_AS_OF), CallerContexts(CALLERS), catalog, store


# ----- get_document_section -----------------------------------------------------------------------


def test_unversioned_lookup_returns_only_the_current_version(versioned):
    tools, contexts, *_ = versioned

    result = tools.get_document_section(contexts.context_for(Team.GENERAL, "acme"), "doc", "s1")

    assert result.version == 2 and "twenty five" in result.text


def test_explicit_version_can_read_a_superseded_version(versioned):
    tools, contexts, *_ = versioned

    result = tools.get_document_section(
        contexts.context_for(Team.GENERAL, "acme"), "doc", "s1", version=1
    )

    assert result.version == 1 and "Old rule" in result.text


@pytest.mark.parametrize("version", [3, 99])
def test_drafts_and_unknown_versions_are_not_found(versioned, version):
    tools, contexts, *_ = versioned

    with pytest.raises(ResourceNotFoundError):
        tools.get_document_section(
            contexts.context_for(Team.HR, "acme"), "doc", "s1", version=version
        )


def test_deleted_versions_are_not_readable(versioned):
    tools, contexts, catalog, store = versioned
    set_document_status(catalog, store, "doc", 1, DocumentStatus.DELETED)

    with pytest.raises(ResourceNotFoundError):
        tools.get_document_section(contexts.context_for(Team.HR, "acme"), "doc", "s1", version=1)


def test_expired_current_documents_are_not_returned_for_unversioned_lookups(versioned):
    tools, contexts, *_ = versioned

    with pytest.raises(ResourceNotFoundError):
        tools.get_document_section(contexts.context_for(Team.GENERAL, "acme"), "expired-doc", "s1")


@pytest.mark.parametrize("version", [0, -1, True, False, 1.5, "1", [1], {"v": 1}])
def test_invalid_versions_are_rejected_not_coerced(versioned, version):
    tools, contexts, *_ = versioned

    with pytest.raises(InvalidRequestError):
        tools.get_document_section(
            contexts.context_for(Team.GENERAL, "acme"), "doc", "s1", version=version
        )


def test_explicit_versions_do_not_bypass_team_or_tenant_isolation(versioned):
    tools, contexts, *_ = versioned
    general = contexts.context_for(Team.GENERAL, "acme")
    other_tenant = contexts.context_for(Team.HR, "globex")

    errors = []
    for context, document_id, version in (
        (general, "hr-doc", 1),  # restricted
        (general, "nope", 1),  # nonexistent
        (other_tenant, "doc", 1),  # other tenant's document
        (other_tenant, "doc", None),
    ):
        with pytest.raises(ResourceNotFoundError) as caught:
            tools.get_document_section(context, document_id, "s1", version=version)
        errors.append((type(caught.value), str(caught.value)))

    assert len(set(errors)) == 1  # indistinguishable: no oracle for what exists


def test_cache_keeps_versions_apart(versioned):
    _, contexts, catalog, _ = versioned
    cache = AuthorizedResultCache(lambda result: result.classification)
    tools = DocumentTools(catalog, cache, today=lambda: EVAL_AS_OF)
    context = contexts.context_for(Team.GENERAL, "acme")

    current = tools.get_document_section(context, "doc", "s1")
    historical = tools.get_document_section(context, "doc", "s1", version=1)
    again = tools.get_document_section(context, "doc", "s1")

    assert (current.version, historical.version, again.version) == (2, 1, 2)
    assert section_cache_key("doc", "s1", None) != section_cache_key("doc", "s1", 1)


def test_model_proposed_versions_are_validated_and_run_with_the_server_context(versioned):
    tools, contexts, *_ = versioned
    executor = ToolExecutor(tools)
    context = contexts.context_for(Team.GENERAL, "acme")

    ok = executor.execute(
        context,
        ToolCall(
            GET_DOCUMENT_SECTION_TOOL, {"document_id": "doc", "section_id": "s1", "version": 1}
        ),
    )
    assert ok.version == 1  # type: ignore[attr-defined]
    with pytest.raises(InvalidRequestError):
        executor.execute(
            context,
            ToolCall(
                GET_DOCUMENT_SECTION_TOOL,
                {"document_id": "doc", "section_id": "s1", "version": "latest"},
            ),
        )
    with pytest.raises(InvalidRequestError):
        executor.execute(
            context,
            ToolCall(
                GET_DOCUMENT_SECTION_TOOL,
                {"document_id": "doc", "section_id": "s1", "tenant_id": "globex"},
            ),
        )


# ----- list_sources -------------------------------------------------------------------------------


def test_list_sources_shows_only_what_is_in_force(versioned):
    tools, contexts, *_ = versioned

    page = tools.list_sources(contexts.context_for(Team.GENERAL, "acme"))

    assert [(s.document_id, s.version) for s in page.sources] == [
        ("doc", 2)
    ]  # no v1, v3, expired or HR
    assert page.total_count == 1


def test_list_sources_is_tenant_and_team_scoped(versioned):
    tools, contexts, *_ = versioned

    hr = tools.list_sources(contexts.context_for(Team.HR, "acme"))
    globex = tools.list_sources(contexts.context_for(Team.HR, "globex"))

    assert {s.document_id for s in hr.sources} == {"doc", "hr-doc"}
    assert globex.sources == () and globex.total_count == 0


# ----- catalog and ingestion lifecycle ------------------------------------------------------------


def test_publishing_a_new_version_supersedes_the_old_one_atomically(versioned):
    _, _, catalog, store = versioned
    publish_version(catalog, store, "doc", 3)

    assert catalog.get("doc", 3).status == DocumentStatus.CURRENT
    assert catalog.get("doc", 2).status == DocumentStatus.SUPERSEDED
    assert catalog.get("doc").version == 3


def test_disallowed_status_transitions_are_rejected(versioned):
    _, _, catalog, store = versioned

    with pytest.raises(IngestionError):
        set_document_status(
            catalog, store, "doc", 1, DocumentStatus.CURRENT
        )  # superseded -> current
    with pytest.raises(IngestionError):
        set_document_status(catalog, store, "doc", 99, DocumentStatus.DELETED)  # unknown version


@pytest.mark.parametrize(
    "mutation",
    [
        {"version": 0},
        {"version": "2"},
        {"status": "published"},
        {"status": None},
        {"effective_date": "not-a-date"},
        {"effective_date": None},
        {"published_date": None},
        {"expires_date": "2020-01-01"},  # before the effective date
        {"tenant_id": "Bad Tenant!"},
        {"classification": "top-secret"},
        {"unexpected_field": "x"},
    ],
)
def test_missing_or_conflicting_lifecycle_metadata_is_rejected(mutation):
    document = {**lifecycle_document(), **mutation}

    with pytest.raises(IngestionError):
        build_document_record(document)


def test_version_without_status_is_rejected():
    document = lifecycle_document()
    del document["status"]

    with pytest.raises(IngestionError):
        build_document_record(document)


def test_duplicate_version_ingestion_is_rejected_and_leaves_the_index_untouched():
    catalog, store = DocumentCatalog(), InMemoryVectorStore()
    ingest_document(lifecycle_document(version=1, status="superseded"), catalog, store)
    before = store.search("annual leave", _everything(), 50)

    with pytest.raises(DuplicateDocumentError):
        ingest_document(lifecycle_document(version=1, status="superseded"), catalog, store)

    assert len(catalog.versions_of("doc")) == 1
    assert (
        store.search("annual leave", _everything(), 50) == before and before
    )  # nothing added or lost


def _everything():
    from src.retrieval.vector_store import LifecycleFilter, RetrievalFilter
    from src.security.policy import DocumentClassification

    return RetrievalFilter(
        frozenset(DocumentClassification),
        lifecycle=LifecycleFilter(frozenset(DocumentStatus), EVAL_AS_OF, apply_date_window=False),
    )
