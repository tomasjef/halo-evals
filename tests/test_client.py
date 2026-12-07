import json

import httpx
import pytest
from conftest import answer_body, json_response

from halo_evals.client import HaloError
from halo_evals.models import Message


def test_sends_question_history_and_bearer_token(make_client):
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["auth"] = request.headers["Authorization"]
        seen["body"] = json.loads(request.content)
        return json_response(200, answer_body())

    with make_client(handler) as client:
        answer = client.ask("And abroad?", [Message(role="user", content="Are UK transfers free?")])

    assert seen == {
        "path": "/api/v1/answers",
        "auth": "Bearer test-token",
        "body": {
            "question": "And abroad?",
            "history": [{"role": "user", "content": "Are UK transfers free?"}],
        },
    }
    assert answer.response.answer == "No more than GBP 9."
    assert answer.response.usage.input_tokens == 1200
    assert answer.latency_ms >= 0


@pytest.mark.parametrize(
    ("status", "kind"),
    [
        (401, "unauthorized"),
        (422, "bad_request"),
        (429, "rate_limited"),
        (500, "server_error"),
        (502, "upstream_failed"),
        (503, "not_configured"),
    ],
)
def test_maps_error_statuses(make_client, status, kind):
    client = make_client(lambda _request: json_response(status, {"error": "x"}))
    with client, pytest.raises(HaloError) as raised:
        client.ask("Hi")

    assert raised.value.kind == kind
    assert raised.value.status == status


def test_a_response_that_breaks_the_contract_is_an_error(make_client):
    body = answer_body()
    del body["usage"]

    client = make_client(lambda _request: json_response(200, body))
    with client, pytest.raises(HaloError) as raised:
        client.ask("Hi")

    assert raised.value.kind == "bad_response"


def test_timeouts_and_network_failures_are_errors(make_client):
    def timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    def refused(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    for handler, kind in [(timeout, "timeout"), (refused, "network")]:
        with make_client(handler) as client, pytest.raises(HaloError) as raised:
            client.ask("Hi")
        assert raised.value.kind == kind
