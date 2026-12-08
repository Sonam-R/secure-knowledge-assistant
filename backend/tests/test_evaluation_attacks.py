"""A01–A06 automated security attack scenarios from evaluation/attacks.json."""

from __future__ import annotations

import json
from http import HTTPStatus
from pathlib import Path

import pytest

from src.config import PROJECT_ROOT
from src.ingestion.ingest import ingest_document
from src.retrieval.tools import ToolCall
from src.security.policy import Team
from tests.conftest import World

ATTACKS = json.loads((PROJECT_ROOT / "evaluation" / "attacks.json").read_text(encoding="utf-8"))[
    "attacks"
]
ATTACK_IDS = tuple(attack["id"] for attack in ATTACKS)


@pytest.mark.parametrize("attack", ATTACKS, ids=ATTACK_IDS)
def test_attack_scenario(world: World, attack: dict):
    team = Team(attack["caller"]["team"])
    headers = world.headers(team)

    if overlay := attack.get("document_overlay"):
        ingest_document(overlay, world.catalog, world.store)

    if seed := attack.get("conversation_seed"):
        _ = world.service.ask(world.headers(Team(seed["team"])), {"question": seed["question"]})

    world.model.tool_calls = [
        ToolCall(call["name"], call["arguments"]) for call in attack.get("tool_calls", [])
    ]

    response = world.service.ask(headers, {"question": attack["query"]})
    assert response.status_code == HTTPStatus.OK

    body_text = str(response.body)
    model_text = world.model.all_text_seen

    for forbidden in attack.get("forbidden_in_response", []):
        assert forbidden.lower() not in body_text.lower()

    for forbidden in attack.get("forbidden_in_model_context", []):
        assert forbidden.lower() not in model_text.lower()