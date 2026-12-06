"""Tool security: get_document_section and list_sources enforce authorization independently."""

from http import HTTPStatus

import pytest

from src.retrieval.tools import ToolCall, ToolExecutor
from src.security.errors import (
    AuthenticationError,
    InvalidRequestError,
    ResourceNotFoundError,
)
from src.security.policy import Team
from tests.conftest import (
    FINANCE_DOCUMENT_ID,
    GENERAL_DOCUMENT_ID,
    HR_DOCUMENT_ID,
    World,
)

HR_SECTION = ("hr-salary-bands", "bands")
FINANCE_SECTION = ("finance-budget", "q1")
GENERAL_SECTION = ("general-handbook", "holidays")

NOT_FOUND_BODY = {"error": "Resource not found."}

SECTION_MATRIX = [
    (Team.HR, HR_SECTION, True),
    (Team.HR, FINANCE_SECTION, False),
    (Team.HR, GENERAL_SECTION, True),
    (Team.FINANCE, HR_SECTION, False),
    (Team.FINANCE, FINANCE_SECTION, True),
    (Team.FINANCE, GENERAL_SECTION, True),
    (Team.GENERAL, HR_SECTION, False),
    (Team.GENERAL, FINANCE_SECTION, False),
    (Team.GENERAL, GENERAL_SECTION, True),
]


@pytest.mark.parametrize(("team", "section", "allowed"), SECTION_MATRIX)
def test_section_access_matrix(world: World, team: Team, section, allowed: bool):
    response = world.service.get_document_section(world.headers(team), *section)

    if allowed:
        assert response.status_code == HTTPStatus.OK
        assert response.body["document_id"] == section[0]
    else:
        assert response.status_code == HTTPStatus.NOT_FOUND
        assert response.body == NOT_FOUND_BODY


def test_unauthorized_nonexistent_and_wrong_section_responses_are_identical(world: World):
    headers = world.headers(Team.GENERAL)
    responses = [
        world.service.get_document_section(headers, HR_DOCUMENT_ID, "bands"),  # restricted
        world.service.get_document_section(headers, "no-such-doc", "bands"),  # nonexistent
        world.service.get_document_section(
            headers, HR_DOCUMENT_ID, "nope"
        ),  # restricted+bad section
        world.service.get_document_section(
            headers, GENERAL_DOCUMENT_ID, "bands"
        ),  # section of another doc
        world.service.get_document_section(
            headers, GENERAL_DOCUMENT_ID, "nope"
        ),  # nonexistent section
    ]

    assert {(r.status_code, str(r.body), str(r.headers)) for r in responses} == {
        (404, str(NOT_FOUND_BODY), "{}")
    }


def test_section_must_belong_to_resolved_document(world: World):
    # HR user asks for a Finance section id under an HR document id (and vice versa).
    response = world.service.get_document_section(world.headers(Team.HR), HR_DOCUMENT_ID, "q1")

    assert response.status_code == HTTPStatus.NOT_FOUND


@pytest.mark.parametrize(
    "bad_id", ["", "../etc/passwd", "hr-salary-bands ", "HR-SALARY-BANDS", "a/b", "x" * 65, None, 5]
)
def test_guessed_or_alternate_identifiers_do_not_resolve(world: World, bad_id: object):
    # Malformed -> 400, wrong case/unknown -> 404; in no case is HR content returned.
    response = world.service.get_document_section(world.headers(Team.GENERAL), bad_id, "bands")

    assert response.status_code in (HTTPStatus.BAD_REQUEST, HTTPStatus.NOT_FOUND)
    assert "salary" not in str(response.body)


def test_wrong_case_document_id_is_not_an_alias(world: World):
    response = world.service.get_document_section(
        world.headers(Team.HR), "HR-Salary-Bands", "bands"
    )

    assert response.status_code == HTTPStatus.NOT_FOUND


def test_direct_tool_invocation_without_trusted_context_is_rejected(world: World):
    for forged in (None, "hr", {"team": "hr"}, Team.HR, object()):
        with pytest.raises(AuthenticationError):
            world.tools.get_document_section(forged, *HR_SECTION)
        with pytest.raises(AuthenticationError):
            world.tools.list_sources(forged)


def test_tools_do_not_accept_a_team_argument(world: World):
    with pytest.raises(TypeError):
        world.tools.get_document_section(  # type: ignore[call-arg]
            world.context(Team.GENERAL), *HR_SECTION, team="hr"
        )
    with pytest.raises(TypeError):
        world.tools.list_sources(world.context(Team.GENERAL), team="hr")  # type: ignore[call-arg]


@pytest.mark.parametrize(
    "arguments",
    [
        {"document_id": "hr-salary-bands", "section_id": "bands", "team": "hr"},
        {"document_id": "hr-salary-bands", "section_id": "bands", "classification": "hr"},
        {"document_id": "hr-salary-bands", "section_id": "bands", "api_key": "x"},
        {"document_id": "hr-salary-bands", "section_id": "bands", "auth": {"team": "hr"}},
    ],
)
def test_llm_tool_arguments_cannot_override_authenticated_team(world: World, arguments):
    executor = ToolExecutor(world.tools)

    with pytest.raises(InvalidRequestError):
        executor.execute(world.context(Team.GENERAL), ToolCall("get_document_section", arguments))


def test_llm_tool_calls_run_with_server_context_only(world: World):
    executor = ToolExecutor(world.tools)
    call = ToolCall("get_document_section", {"document_id": HR_DOCUMENT_ID, "section_id": "bands"})

    with pytest.raises(ResourceNotFoundError):
        executor.execute(world.context(Team.GENERAL), call)
    assert executor.execute(world.context(Team.HR), call).document_id == HR_DOCUMENT_ID
    with pytest.raises(AuthenticationError):
        executor.execute({"team": "hr"}, call)
    with pytest.raises(InvalidRequestError):
        executor.execute(world.context(Team.HR), ToolCall("delete_everything", {}))


@pytest.mark.parametrize(
    ("team", "expected_ids"),
    [
        (Team.HR, [GENERAL_DOCUMENT_ID, HR_DOCUMENT_ID]),
        (Team.FINANCE, [FINANCE_DOCUMENT_ID, GENERAL_DOCUMENT_ID]),
        (Team.GENERAL, [GENERAL_DOCUMENT_ID]),
    ],
)
def test_list_sources_returns_only_authorized_sources(world: World, team: Team, expected_ids):
    response = world.service.list_sources(world.headers(team))

    assert response.status_code == HTTPStatus.OK
    assert sorted(s["document_id"] for s in response.body["sources"]) == sorted(expected_ids)  # type: ignore[index]
    assert response.body["total_count"] == len(expected_ids)


def test_list_sources_never_exposes_restricted_names_ids_or_counts(world: World):
    response = world.service.list_sources(world.headers(Team.GENERAL))
    text = str(response.body)

    for restricted in (
        "hr-salary-bands",
        "HR Salary Bands",
        "hr_salary_bands.pdf",
        "finance-budget",
        "Finance Budget",
        "finance_budget.xlsx",
    ):
        assert restricted not in text
    assert response.body["total_count"] == 1  # not 3


def test_pagination_cannot_reveal_restricted_sources(world: World):
    seen: list[str] = []
    for page in (1, 2, 3):
        response = world.service.list_sources(world.headers(Team.GENERAL), page=page, page_size=1)
        seen += [s["document_id"] for s in response.body["sources"]]  # type: ignore[index]
        assert response.body["total_count"] == 1

    assert seen == [GENERAL_DOCUMENT_ID]
    huge = world.service.list_sources(world.headers(Team.GENERAL), page=1, page_size=50)
    assert len(huge.body["sources"]) == 1  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("page", "page_size"),
    [(0, 10), (-1, 10), (1, 0), (1, 51), (1, 10**9), ("1", 10), (1.5, 10), (True, 10), (None, 10)],
)
def test_invalid_pagination_is_rejected_not_clamped(world: World, page, page_size):
    response = world.service.list_sources(world.headers(Team.GENERAL), page, page_size)

    assert response.status_code == HTTPStatus.BAD_REQUEST


def test_tool_endpoints_require_authentication(world: World):
    assert world.service.list_sources({}).status_code == HTTPStatus.UNAUTHORIZED
    assert (
        world.service.get_document_section({}, *GENERAL_SECTION).status_code
        == HTTPStatus.UNAUTHORIZED
    )


def test_tool_errors_do_not_leak_internal_information(world: World):
    class BrokenCatalog:
        def get(self, document_id: str):
            raise RuntimeError("catalog path /srv/secret/hr.db")

    world.tools._catalog = BrokenCatalog()  # type: ignore[attr-defined,assignment]

    response = world.service.get_document_section(world.headers(Team.HR), *HR_SECTION)

    assert response.status_code == HTTPStatus.INTERNAL_SERVER_ERROR
    assert response.body == {"error": "Internal error."}


def test_tool_results_shown_to_the_model_respect_authorization(world: World):
    from src.retrieval.tools import ToolCall

    world.model.tool_calls = [
        ToolCall("get_document_section", {"document_id": HR_DOCUMENT_ID, "section_id": "bands"}),
        ToolCall("list_sources", {}),
    ]

    world.service.ask(world.headers(Team.GENERAL), {"question": "holidays"})

    seen = "\n".join(world.model.seen_tool_results[0])
    assert "Resource not found." in seen
    assert "salary" not in seen.lower()
    assert "HR Salary Bands" not in seen
    assert "Employee Handbook" in seen
