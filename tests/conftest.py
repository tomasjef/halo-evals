import json
from collections.abc import Callable

import httpx
import pytest

from halo_evals.client import HaloClient


def answer_body(answer: str = "No more than GBP 9.", **overrides: object) -> dict:
    body = {
        "answer": answer,
        "sources": [
            {
                "document": "halo_payments_limits_and_fees.pdf",
                "passage": "fees (part 2)",
                "url": "/documents/5",
            }
        ],
        "retrieved": [
            {"rank": 1, "document": "halo_payments_limits_and_fees.pdf", "passage": "fees (part 2)"}
        ],
        "model": "gpt-4.1-mini-2025-04-14",
        "usage": {"input_tokens": 1200, "output_tokens": 40},
        "timings_ms": {"retrieval": 300, "generation": 1200},
        "parse_error": False,
    }
    body.update(overrides)
    return body


@pytest.fixture
def make_client() -> Callable[[Callable[[httpx.Request], httpx.Response]], HaloClient]:
    """A HaloClient whose HTTP calls go to a handler instead of the network."""

    def build(handler: Callable[[httpx.Request], httpx.Response]) -> HaloClient:
        return HaloClient("http://halo.test", "test-token", transport=httpx.MockTransport(handler))

    return build


def json_response(status: int, body: dict) -> httpx.Response:
    return httpx.Response(status, content=json.dumps(body), headers={"Content-Type": "application/json"})
