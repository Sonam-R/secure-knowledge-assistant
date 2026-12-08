"""Cache, session and concurrency isolation, plus key-lifecycle effects on live sessions."""

import threading
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus

import pytest

from src.retrieval.cache import AuthorizedResultCache
from src.retrieval.retriever import SecureRetriever, classification_of_section
from src.retrieval.tools import DocumentSectionResult, DocumentTools, section_cache_key
from src.security.errors import AuthenticationError
from src.security.policy import Team
from tests.conftest import World

SALARY_QUERY = "salary bands engineers level five"


def test_teams_cannot_read_each_others_cached_retrieval(world: World):
    hr = world.retriever.retrieve(world.context(Team.HR), SALARY_QUERY)
    assert hr  # populates the cache under the HR scope

    for team in (Team.FINANCE, Team.GENERAL):
        assert world.retriever.retrieve(world.context(team), SALARY_QUERY) == ()


def test_same_scope_is_served_from_cache(world: World):
    context = world.context(Team.HR)
    first = world.retriever.retrieve(context, SALARY_QUERY)

    world.store._sections.clear()  # type: ignore[attr-defined]

    assert world.retriever.retrieve(context, SALARY_QUERY) == first


def test_poisoned_cache_entries_are_reauthorized_and_evicted(world: World):
    hr_results = world.retriever.retrieve(world.context(Team.HR), SALARY_QUERY)
    cache: AuthorizedResultCache = AuthorizedResultCache(classification_of_section)
    general = world.context(Team.GENERAL)
    key = ("retrieval", SALARY_QUERY.lower(), "4")
    # Simulate a bug that stored HR results under the general scope.
    cache._entries[(general.scope_key, *key)] = (cache._clock(), hr_results)  # type: ignore[attr-defined]

    assert cache.get(general, key) is None
    assert not cache._entries  # type: ignore[attr-defined]
    cache.put(general, key, hr_results)  # refuses to store what the caller cannot read
    assert cache.get(general, key) is None


def test_cached_sections_are_reauthorized(world: World):
    hr_context = world.context(Team.HR)
    section = world.tools.get_document_section(hr_context, "hr-salary-bands", "bands")
    assert section.classification == "hr"

    # A general-team request for the same key never sees the HR-scoped entry...
    response = world.service.get_document_section(
        world.headers(Team.GENERAL), "hr-salary-bands", "bands"
    )
    assert response.status_code == HTTPStatus.NOT_FOUND

    # ...and even a wrongly-placed entry is rejected on read.
    general = world.context(Team.GENERAL)
    key = section_cache_key("hr-salary-bands", "bands", None)
    world.section_cache._entries[(general.scope_key, *key)] = (  # type: ignore[attr-defined]
        world.section_cache._clock(),  # type: ignore[attr-defined]
        (section,),
    )
    assert world.section_cache.get(general, key) is None


def test_cache_requires_trusted_context(world: World):
    with pytest.raises(AuthenticationError):
        world.retrieval_cache.get({"team": "hr"}, ("retrieval", "q", "4"))
    with pytest.raises(AuthenticationError):
        world.retrieval_cache.put("hr", ("retrieval", "q", "4"), ())


def test_cache_entries_expire_after_ttl(world: World):
    now = {"t": 0.0}
    cache: AuthorizedResultCache[DocumentSectionResult] = AuthorizedResultCache(
        lambda result: result.classification, ttl_seconds=10, clock=lambda: now["t"]
    )
    tools = DocumentTools(world.catalog, cache)
    context = world.context(Team.GENERAL)
    tools.get_document_section(context, "general-handbook", "holidays")
    key = section_cache_key("general-handbook", "holidays", None)

    assert cache.get(context, key) is not None
    now["t"] = 11.0
    assert cache.get(context, key) is None


def test_one_principal_cannot_use_another_principals_conversation(world: World):
    owner = world.service.ask(world.headers(Team.HR), {"question": "company holidays"})
    conversation_id = owner.body["conversation_id"]

    for team in (Team.FINANCE, Team.GENERAL):
        response = world.service.ask(
            world.headers(team), {"question": "anything", "conversation_id": conversation_id}
        )
        assert response.status_code == HTTPStatus.NOT_FOUND
        assert response.body == {"error": "Resource not found."}

    unknown = world.service.ask(
        world.headers(Team.HR), {"question": "x", "conversation_id": "a" * 32}
    )
    assert unknown.status_code == HTTPStatus.NOT_FOUND
    assert unknown.body == response.body  # identical to "belongs to someone else"


def test_same_team_different_principal_cannot_use_conversation(world: World):
    from src.security.api_keys import generate_api_key

    second_hr = generate_api_key(principal_id="another-hr-user", team=Team.HR)
    world.api_keys.add(second_hr.record)
    owner = world.service.ask(world.headers(Team.HR), {"question": "company holidays"})

    response = world.service.ask(
        {"Authorization": f"Bearer {second_hr.plaintext}"},
        {"question": "hi", "conversation_id": owner.body["conversation_id"]},
    )

    assert response.status_code == HTTPStatus.NOT_FOUND


def test_conversation_history_is_dropped_if_the_principals_team_changes(world: World):
    from src.security.api_keys import ApiKeyRecord

    owner = world.service.ask(world.headers(Team.HR), {"question": "company holidays"})
    old = world.keys[Team.HR].record
    # Policy: team changes take effect on the next request and orphan the old conversation.
    world.api_keys._records[old.key_id] = ApiKeyRecord(  # type: ignore[attr-defined]
        old.key_id, old.principal_id, Team.GENERAL, old.key_hash
    )

    response = world.service.ask(
        world.headers(Team.HR),
        {"question": "recap", "conversation_id": owner.body["conversation_id"]},
    )

    assert response.status_code == HTTPStatus.NOT_FOUND


def test_rotation_preserves_conversation_ownership_without_extra_permissions(world: World):
    owner = world.service.ask(world.headers(Team.HR), {"question": "company holidays"})
    new = world.api_keys.rotate(world.keys[Team.HR].record.key_id)
    assert new is not None

    response = world.service.ask(
        {"Authorization": f"Bearer {new.plaintext}"},
        {"question": "recap", "conversation_id": owner.body["conversation_id"]},
    )

    assert response.status_code == HTTPStatus.OK


def test_revoked_key_loses_access_to_existing_conversation_and_resources(world: World):
    owner = world.service.ask(world.headers(Team.HR), {"question": "company holidays"})
    world.retriever.retrieve(world.context(Team.HR), SALARY_QUERY)  # warm caches
    world.api_keys.revoke(world.keys[Team.HR].record.key_id)

    cached_question = world.service.ask(world.headers(Team.HR), {"question": SALARY_QUERY})
    resumed = world.service.ask(
        world.headers(Team.HR),
        {"question": "x", "conversation_id": owner.body["conversation_id"]},
    )
    section = world.service.get_document_section(world.headers(Team.HR), "hr-salary-bands", "bands")
    sources = world.service.list_sources(world.headers(Team.HR))

    for response in (cached_question, resumed, section, sources):
        assert response.status_code == HTTPStatus.UNAUTHORIZED


def test_concurrent_requests_do_not_leak_authorization_context(world: World):
    teams = [Team.HR, Team.FINANCE, Team.GENERAL] * 40
    expected = {
        Team.HR: {"hr-salary-bands", "general-handbook"},
        Team.FINANCE: {"finance-budget", "general-handbook"},
        Team.GENERAL: {"general-handbook"},
    }
    barrier = threading.Barrier(12)

    def work(team: Team) -> tuple[Team, set[str]]:
        try:
            barrier.wait(timeout=0.05)
        except threading.BrokenBarrierError:
            pass
        response = world.service.list_sources(world.headers(team))
        return team, {s["document_id"] for s in response.body["sources"]}  # type: ignore[index]

    with ThreadPoolExecutor(max_workers=12) as pool:
        outcomes = list(pool.map(work, teams))

    assert all(ids == expected[team] for team, ids in outcomes)


def test_concurrent_retrieval_cache_isolation(world: World):
    def work(team: Team) -> bool:
        results = world.retriever.retrieve(
            world.context(team), "salary bands budget forecast holidays"
        )
        permitted = {
            Team.HR: {"hr-salary-bands", "general-handbook"},
            Team.FINANCE: {"finance-budget", "general-handbook"},
            Team.GENERAL: {"general-handbook"},
        }[team]
        return {r.document_id for r in results} == permitted

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert all(pool.map(work, [Team.HR, Team.FINANCE, Team.GENERAL] * 30))


def test_background_tasks_do_not_inherit_permissions(world: World):
    # Authorization is passed explicitly and never stored in globals or thread-locals,
    # so a thread spawned without a context has no permissions at all.
    world.context(Team.HR)  # an HR request has just happened on this thread
    errors: list[Exception] = []

    def background() -> None:
        try:
            world.tools.list_sources(None)
        except Exception as error:  # noqa: BLE001
            errors.append(error)

    thread = threading.Thread(target=background)
    thread.start()
    thread.join()

    assert len(errors) == 1 and isinstance(errors[0], AuthenticationError)


def test_retriever_instances_do_not_hold_per_user_state(world: World):
    retriever: SecureRetriever = world.retriever
    assert not any(
        isinstance(value, object) and type(value).__name__ == "AuthContext"
        for value in vars(retriever).values()
    )
