"""Authentication: API-key validation, key lifecycle and safe failure behavior."""

import logging
from datetime import UTC, datetime, timedelta
from http import HTTPStatus

import pytest

from src.security.api_keys import (
    ApiKeyConfigurationError,
    ApiKeyRecord,
    InMemoryApiKeyStore,
    generate_api_key,
    hash_secret,
    load_api_key_records,
    parse_api_key,
)
from src.security.authentication import Authenticator
from src.security.context import AuthContext, require_auth_context
from src.security.errors import AuthenticationError, InternalSecurityError
from src.security.policy import Team
from tests.conftest import World, future

UNAUTHENTICATED = HTTPStatus.UNAUTHORIZED


def _ask(world: World, headers: dict[str, str]):
    return world.service.ask(headers, {"question": "company holidays"})


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": ""},
        {"Authorization": "Bearer"},
        {"Authorization": "Bearer "},
        {"Authorization": "Basic abc"},
        {"Authorization": "Bearer not-a-key"},
        {"Authorization": "Bearer ska_0123456789abcdef_short"},
        {"Authorization": "Bearer ska_ZZZZZZZZZZZZZZZZ_" + "a" * 43},
        {"Authorization": "Bearer " + "x" * 5000},
        {"X-Api-Key": "ska_0123456789abcdef_" + "a" * 43},  # wrong header
    ],
)
def test_missing_or_malformed_credentials_return_401(world: World, headers: dict[str, str]):
    response = _ask(world, headers)

    assert response.status_code == UNAUTHENTICATED
    assert response.body == {"error": "Authentication required."}
    assert response.headers["WWW-Authenticate"] == "Bearer"


def test_unknown_key_with_valid_format_returns_401(world: World):
    forged = generate_api_key(principal_id="mallory", team=Team.HR)  # never registered

    response = _ask(world, {"Authorization": f"Bearer {forged.plaintext}"})

    assert response.status_code == UNAUTHENTICATED


def test_wrong_secret_for_real_key_id_returns_401(world: World):
    real = world.keys[Team.HR].plaintext
    tampered = real[:-1] + ("a" if real[-1] != "a" else "b")

    assert _ask(world, {"Authorization": f"Bearer {tampered}"}).status_code == UNAUTHENTICATED


def test_duplicate_authorization_headers_are_rejected(world: World):
    headers = {
        "Authorization": "Bearer x",
        "authorization": world.headers(Team.HR)["Authorization"],
    }

    assert _ask(world, headers).status_code == UNAUTHENTICATED


def test_header_name_is_case_insensitive(world: World):
    token = world.keys[Team.GENERAL].plaintext

    assert _ask(world, {"AUTHORIZATION": f"bearer {token}"}).status_code == HTTPStatus.OK


def test_revoked_key_returns_401(world: World):
    key = world.keys[Team.HR]
    assert _ask(world, world.headers(Team.HR)).status_code == HTTPStatus.OK

    assert world.api_keys.revoke(key.record.key_id) is True

    assert _ask(world, world.headers(Team.HR)).status_code == UNAUTHENTICATED


def test_expired_key_returns_401():
    now = datetime(2030, 1, 1, tzinfo=UTC)
    generated = generate_api_key(
        principal_id="temp", team=Team.FINANCE, expires_at=now + timedelta(days=1)
    )
    store = InMemoryApiKeyStore([generated.record])
    clock = {"now": now}
    authenticator = Authenticator(store, clock=lambda: clock["now"])
    headers = {"Authorization": f"Bearer {generated.plaintext}"}

    assert authenticator.authenticate(headers).team == Team.FINANCE
    clock["now"] = now + timedelta(days=1)  # exactly at expiry counts as expired
    with pytest.raises(AuthenticationError):
        authenticator.authenticate(headers)


def test_valid_key_resolves_server_side_team(world: World):
    for team in Team:
        context = world.context(team)
        assert context.team == team
        assert context.principal_id == f"{team.value}-user"


def test_client_supplied_team_cannot_override_identity(world: World):
    # Body field, header and query-style values are all ignored or rejected; team stays server-side.
    body_response = world.service.ask(
        world.headers(Team.GENERAL), {"question": "salary bands", "team": "hr"}
    )
    assert body_response.status_code == HTTPStatus.BAD_REQUEST

    headers = {**world.headers(Team.GENERAL), "X-Team": "hr", "Team": "hr"}
    response = world.service.ask(headers, {"question": "salary bands engineers"})
    assert response.status_code == HTTPStatus.OK
    assert "Salary" not in str(response.body)
    assert world.context(Team.GENERAL).team == Team.GENERAL


def test_api_key_in_body_is_rejected_and_not_used(world: World):
    key = world.keys[Team.HR].plaintext

    response = world.service.ask({}, {"question": "salary", "api_key": key})

    assert response.status_code == UNAUTHENTICATED  # unauthenticated callers learn nothing else


def test_authenticated_request_with_api_key_in_body_is_rejected(world: World):
    key = world.keys[Team.HR].plaintext

    response = world.service.ask(world.headers(Team.GENERAL), {"question": "x", "api_key": key})

    assert response.status_code == HTTPStatus.BAD_REQUEST


def test_forged_context_objects_are_rejected(world: World):
    with pytest.raises(TypeError):
        AuthContext(principal_id="x", key_id="y", team=Team.HR, _issuer=object())
    with pytest.raises(AuthenticationError):
        require_auth_context({"team": "hr"})
    context = world.context(Team.GENERAL)
    with pytest.raises(AttributeError):
        context.team = Team.HR  # type: ignore[misc]


def test_plaintext_key_is_never_stored():
    generated = generate_api_key(principal_id="alice", team=Team.HR)
    parsed = parse_api_key(generated.plaintext)

    assert parsed is not None
    assert generated.record.key_hash == hash_secret(parsed.secret)
    assert parsed.secret not in repr(generated.record)
    assert len(generated.record.key_hash) == 64


def test_generated_keys_are_unique_and_high_entropy():
    keys = {generate_api_key(principal_id="a", team=Team.HR).plaintext for _ in range(50)}

    assert len(keys) == 50
    assert all(parse_api_key(key) is not None for key in keys)


def test_rotation_keeps_team_and_revokes_old_key(world: World):
    old = world.keys[Team.FINANCE]

    new = world.api_keys.rotate(old.record.key_id)

    assert new is not None
    assert new.record.team == Team.FINANCE  # never gains permissions
    assert new.record.principal_id == old.record.principal_id
    assert new.record.key_id != old.record.key_id
    new_context = world.authenticator.authenticate({"Authorization": f"Bearer {new.plaintext}"})
    assert new_context.team == Team.FINANCE
    with pytest.raises(AuthenticationError):
        world.authenticator.authenticate(world.headers(Team.FINANCE))


def test_rotating_a_revoked_or_unknown_key_returns_none(world: World):
    world.api_keys.revoke(world.keys[Team.HR].record.key_id)

    assert world.api_keys.rotate(world.keys[Team.HR].record.key_id) is None
    assert world.api_keys.rotate("0" * 16) is None


def test_storage_failure_fails_closed():
    class BrokenStore:
        def get_by_key_id(self, key_id: str) -> ApiKeyRecord | None:
            raise RuntimeError("database down")

    generated = generate_api_key(principal_id="alice", team=Team.HR)
    authenticator = Authenticator(BrokenStore())

    with pytest.raises(InternalSecurityError):
        authenticator.authenticate({"Authorization": f"Bearer {generated.plaintext}"})


def test_record_with_unknown_team_fails_closed():
    generated = generate_api_key(principal_id="alice", team=Team.HR)
    bad_record = ApiKeyRecord(
        key_id=generated.record.key_id,
        principal_id="alice",
        team="superuser",  # type: ignore[arg-type]
        key_hash=generated.record.key_hash,
    )

    class Store:
        def get_by_key_id(self, key_id: str) -> ApiKeyRecord | None:
            return bad_record

    with pytest.raises(InternalSecurityError):
        Authenticator(Store()).authenticate({"Authorization": f"Bearer {generated.plaintext}"})


def test_keys_never_appear_in_logs_or_error_responses(
    world: World, caplog: pytest.LogCaptureFixture
):
    caplog.set_level(logging.DEBUG)
    real_key = world.keys[Team.HR].plaintext
    parsed = parse_api_key(real_key)
    assert parsed is not None
    attempts = [
        {"Authorization": f"Bearer {real_key}"},
        {"Authorization": f"Bearer {real_key[:-2]}zz"},
        {"Authorization": "Bearer garbage-secret-value"},
    ]
    responses = [world.service.ask(headers, {"question": "holidays"}) for headers in attempts]
    world.api_keys.revoke(world.keys[Team.HR].record.key_id)
    responses.append(world.service.ask(attempts[0], {"question": "holidays"}))

    logged = caplog.text
    assert parsed.secret not in logged
    assert "garbage-secret-value" not in logged
    assert real_key not in logged
    assert all(parsed.secret not in str(response.body) for response in responses)


def test_failure_reasons_are_not_distinguishable_by_clients(world: World):
    world.api_keys.revoke(world.keys[Team.HR].record.key_id)
    forged = generate_api_key(principal_id="m", team=Team.HR)
    responses = [
        world.service.ask({}, {"question": "x"}),
        world.service.ask(world.headers(Team.HR), {"question": "x"}),  # revoked
        world.service.ask({"Authorization": f"Bearer {forged.plaintext}"}, {"question": "x"}),
        world.service.ask({"Authorization": "Bearer junk"}, {"question": "x"}),
    ]

    assert {(r.status_code, str(r.body)) for r in responses} == {
        (401, str({"error": "Authentication required."}))
    }


def test_load_api_key_records_accepts_hashes_and_rejects_bad_input():
    generated = generate_api_key(principal_id="alice", team=Team.HR, expires_at=future())
    import json

    entry = {
        "key_id": generated.record.key_id,
        "principal_id": "alice",
        "team": "hr",
        "key_hash": generated.record.key_hash,
        "expires_at": generated.record.expires_at.isoformat()
        if generated.record.expires_at
        else None,
    }
    assert load_api_key_records(json.dumps([entry]))[0].team == Team.HR
    assert load_api_key_records("") == []

    bad_inputs = [
        "not json",
        '{"a": 1}',
        json.dumps([{**entry, "team": "admin"}]),
        json.dumps([{**entry, "key_hash": generated.plaintext}]),  # plaintext key in hash field
        json.dumps([{**entry, "expires_at": "2030-01-01T00:00:00"}]),  # naive date
        json.dumps([{**entry, "extra": 1}]),
        json.dumps([entry, entry]),  # duplicate key_id
    ]
    for raw in bad_inputs:
        with pytest.raises(ApiKeyConfigurationError):
            load_api_key_records(raw)
