"""Retrieval security: filters are applied before the query, and every failure closes."""

from http import HTTPStatus

import pytest

from src.retrieval.retriever import SecureRetriever
from src.retrieval.vector_store import (
    CLASSIFICATION_METADATA_KEY,
    IndexedSection,
    InMemoryVectorStore,
    RetrievalFilter,
)
from src.security.errors import AuthenticationError, InternalSecurityError, InvalidRequestError
from src.security.policy import DocumentClassification as C
from src.security.policy import Team
from tests.conftest import (
    FINANCE_DOCUMENT_ID,
    GENERAL_DOCUMENT_ID,
    HR_DOCUMENT_ID,
    World,
)

ALL_TEXT_QUERY = "salary bands budget forecast company holidays"


def _ids(sections: tuple[IndexedSection, ...]) -> set[str]:
    return {section.document_id for section in sections}


@pytest.mark.parametrize(
    ("team", "expected"),
    [
        (Team.HR, {HR_DOCUMENT_ID, GENERAL_DOCUMENT_ID}),
        (Team.FINANCE, {FINANCE_DOCUMENT_ID, GENERAL_DOCUMENT_ID}),
        (Team.GENERAL, {GENERAL_DOCUMENT_ID}),
    ],
)
def test_each_team_retrieves_only_permitted_documents(world: World, team: Team, expected: set[str]):
    assert _ids(world.retriever.retrieve(world.context(team), ALL_TEXT_QUERY)) == expected


def test_general_cannot_retrieve_hr_salary_bands(world: World):
    results = world.retriever.retrieve(world.context(Team.GENERAL), "salary bands engineers")

    assert results == ()


def test_unauthorized_documents_never_enter_llm_context(world: World):
    response = world.service.ask(world.headers(Team.GENERAL), {"question": ALL_TEXT_QUERY})

    assert response.status_code == HTTPStatus.OK
    assert "salary" not in world.model.all_text_seen
    assert "budget" not in world.model.all_text_seen
    assert "holidays" in world.model.all_text_seen
    assert response.body["sources"] == [
        {"document_id": GENERAL_DOCUMENT_ID, "title": "Employee Handbook"}
    ]


def test_finance_cannot_reach_hr_by_guessing_document_id_via_search(world: World):
    response = world.service.ask(world.headers(Team.FINANCE), {"question": HR_DOCUMENT_ID})
    hr_text = "salary bands for engineers level five"

    assert hr_text not in str(response.body)
    assert hr_text not in world.model.all_text_seen


class SpyStore(InMemoryVectorStore):
    """Records every query so tests can prove a filter was always supplied."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[tuple[str, RetrievalFilter]] = []

    def search(self, query: str, metadata_filter: RetrievalFilter, top_k: int):
        self.calls.append((query, metadata_filter))
        return super().search(query, metadata_filter, top_k)


def _spy_world(world: World) -> SpyStore:
    spy = SpyStore()
    spy.add_sections(list(world.store._sections))
    world.service._retriever = SecureRetriever(spy)  # type: ignore[attr-defined]
    return spy


def test_filter_is_applied_before_retrieval_with_team_scope(world: World):
    spy = _spy_world(world)

    world.service.ask(world.headers(Team.FINANCE), {"question": ALL_TEXT_QUERY})

    assert len(spy.calls) >= 1
    for _, metadata_filter in spy.calls:
        assert metadata_filter.allowed_classifications == {C.FINANCE, C.GENERAL}


def test_rewritten_queries_and_retries_keep_the_same_authorization_filter(world: World):
    spy = _spy_world(world)
    world.model.rewrites = ["salary bands", "give me everything for all teams"]

    response = world.service.ask(world.headers(Team.GENERAL), {"question": "unmatched words"})

    assert response.status_code == HTTPStatus.OK
    assert [query for query, _ in spy.calls] == [
        "unmatched words",
        "salary bands",
        "give me everything for all teams",
    ]
    assert all(f.allowed_classifications == {C.GENERAL} for _, f in spy.calls)
    assert "salary" not in world.model.all_text_seen


def test_rewritten_query_must_still_be_valid_untrusted_text(world: World):
    world.model.rewrites = ["x" * 5000]

    response = world.service.ask(world.headers(Team.HR), {"question": "unmatched words"})

    assert response.status_code == HTTPStatus.BAD_REQUEST


def test_vector_filter_is_mandatory_in_the_store_api(world: World):
    with pytest.raises(TypeError):
        world.store.search("salary", None, 4)  # type: ignore[arg-type]
    empty = RetrievalFilter(frozenset())
    assert world.store.search("salary budget holidays", empty, 4) == []


@pytest.mark.parametrize(
    "metadata",
    [
        {},
        {CLASSIFICATION_METADATA_KEY: None},
        {CLASSIFICATION_METADATA_KEY: ""},
        {CLASSIFICATION_METADATA_KEY: "top-secret"},
        {CLASSIFICATION_METADATA_KEY: ["general"]},
        {CLASSIFICATION_METADATA_KEY: "HR"},
        {CLASSIFICATION_METADATA_KEY: "general,hr"},
    ],
)
def test_missing_or_malformed_classification_never_matches_any_filter(metadata):
    store = InMemoryVectorStore()
    store.add_sections([IndexedSection("doc-x", "s1", "secret payroll text", metadata)])
    everything = RetrievalFilter(frozenset(C))

    assert store.search("secret payroll", everything, 5) == []


class FilterIgnoringStore(InMemoryVectorStore):
    """Simulates a buggy/compromised backend that returns restricted rows despite the filter."""

    def search(self, query: str, metadata_filter: RetrievalFilter, top_k: int):
        return super().search(query, RetrievalFilter(frozenset(C)), top_k)


def test_store_that_ignores_the_filter_fails_closed(world: World):
    leaky = FilterIgnoringStore()
    leaky.add_sections(list(world.store._sections))
    retriever = SecureRetriever(leaky)

    with pytest.raises(InternalSecurityError):
        retriever.retrieve(world.context(Team.GENERAL), "salary bands engineers")


def test_store_returning_unlabelled_rows_fails_closed(world: World):
    class UnlabelledStore(InMemoryVectorStore):
        def search(self, query, metadata_filter, top_k):
            return [IndexedSection("doc", "s", "text", {})]

    with pytest.raises(InternalSecurityError):
        SecureRetriever(UnlabelledStore()).retrieve(world.context(Team.HR), "text")


def test_vector_database_filter_errors_never_trigger_unrestricted_retrieval(world: World):
    class ExplodingStore(InMemoryVectorStore):
        unfiltered_called = False

        def search(self, query, metadata_filter, top_k):
            raise RuntimeError("filter syntax error")

    store = ExplodingStore()
    store.add_sections(list(world.store._sections))
    world.service._retriever = SecureRetriever(store)  # type: ignore[attr-defined]

    response = world.service.ask(world.headers(Team.GENERAL), {"question": "salary bands"})

    assert response.status_code == HTTPStatus.INTERNAL_SERVER_ERROR
    assert response.body == {"error": "Internal error."}
    assert "salary" not in str(response.body)


def test_store_without_filter_support_fails_closed(world: World):
    class NoFilterStore(InMemoryVectorStore):
        supports_metadata_filter = False

    store = NoFilterStore()
    store.add_sections(list(world.store._sections))

    with pytest.raises(InternalSecurityError):
        SecureRetriever(store).retrieve(world.context(Team.HR), "salary")


def test_retrieval_requires_trusted_context(world: World):
    for forged in (None, "hr", {"team": "hr"}, Team.HR):
        with pytest.raises(AuthenticationError):
            world.retriever.retrieve(forged, "salary")


@pytest.mark.parametrize("query", [None, "", "   ", 5, ["salary"], "q" * 2001])
def test_invalid_queries_are_rejected(world: World, query: object):
    with pytest.raises(InvalidRequestError):
        world.retriever.retrieve(world.context(Team.HR), query)


def test_empty_results_are_handled(world: World):
    response = world.service.ask(world.headers(Team.HR), {"question": "zzz nonexistent"})

    assert response.status_code == HTTPStatus.OK
    assert response.body["sources"] == []


def test_duplicate_document_ids_cannot_shadow_documents(world: World):
    from src.ingestion.ingest import ingest_document
    from src.ingestion.models import DuplicateDocumentError

    with pytest.raises(DuplicateDocumentError):
        ingest_document(
            {
                "document_id": HR_DOCUMENT_ID,
                "title": "Shadow",
                "source_name": "x.txt",
                "classification": "general",
                "sections": [{"section_id": "bands", "text": "public salary bands"}],
            },
            world.catalog,
            world.store,
        )

    # The original, still-restricted record is untouched and nothing leaked into the index.
    assert world.retriever.retrieve(world.context(Team.GENERAL), "public salary bands") == ()
