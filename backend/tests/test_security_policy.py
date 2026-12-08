"""Centralized authorization policy: the team x classification matrix and deny-by-default."""

import pytest

from src.security.errors import InternalSecurityError, ResourceNotFoundError
from src.security.policy import (
    DocumentClassification,
    Team,
    can_access_document,
    can_access_section,
    can_view_source,
    permitted_classifications,
    require_document_access,
    require_section_access,
)

H, F, G = DocumentClassification.HR, DocumentClassification.FINANCE, DocumentClassification.GENERAL

MATRIX = [
    (Team.HR, H, True),
    (Team.HR, F, False),
    (Team.HR, G, True),
    (Team.FINANCE, H, False),
    (Team.FINANCE, F, True),
    (Team.FINANCE, G, True),
    (Team.GENERAL, H, False),
    (Team.GENERAL, F, False),
    (Team.GENERAL, G, True),
]


@pytest.mark.parametrize(("team", "classification", "allowed"), MATRIX)
def test_every_team_classification_combination(team, classification, allowed):
    assert can_access_document(team, classification) is allowed
    assert can_view_source(team, classification) is allowed
    assert can_access_section(team, classification, classification) is allowed
    if allowed:
        require_document_access(team, classification)
        require_section_access(team, classification, classification)
    else:
        with pytest.raises(ResourceNotFoundError):
            require_document_access(team, classification)
        with pytest.raises(ResourceNotFoundError):
            require_section_access(team, classification, classification)


def test_permitted_classifications_per_team():
    assert permitted_classifications(Team.HR) == {H, G}
    assert permitted_classifications(Team.FINANCE) == {F, G}
    assert permitted_classifications(Team.GENERAL) == {G}


@pytest.mark.parametrize("bad_team", [None, "", "admin", "HR", "hr ", 1, ["hr"], object()])
def test_unknown_teams_are_denied(bad_team):
    assert can_access_document(bad_team, G) is False
    assert can_view_source(bad_team, G) is False
    with pytest.raises(InternalSecurityError):
        permitted_classifications(bad_team)


@pytest.mark.parametrize(
    "bad_classification", [None, "", "secret", "HR", "hr,finance", 0, ["general"], {"a": 1}]
)
def test_unknown_or_malformed_classifications_are_denied_for_everyone(bad_classification):
    for team in Team:
        assert can_access_document(team, bad_classification) is False
        assert can_access_section(team, bad_classification, G) is False
        assert can_access_section(team, G, bad_classification) is False


def test_conflicting_document_and_section_classifications_are_denied():
    assert can_access_section(Team.HR, G, H) is False
    assert can_access_section(Team.HR, H, G) is False


def test_policy_table_cannot_be_mutated():
    from src.security import policy

    with pytest.raises(TypeError):
        policy._TEAM_ACCESS[Team.GENERAL] = frozenset({H})  # type: ignore[index]
    assert isinstance(permitted_classifications(Team.GENERAL), frozenset)
