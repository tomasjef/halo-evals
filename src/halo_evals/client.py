"""HTTP client for Halo's POST /api/v1/answers.

Responses are validated against the API contract, so a change on the Halo
side shows up as a clear error here instead of a wrong score later.
"""

import time
from typing import Literal, Self

import httpx
from pydantic import BaseModel, ValidationError

from halo_evals.models import Message

ErrorKind = Literal[
    "unauthorized",
    "not_configured",
    "rate_limited",
    "upstream_failed",
    "bad_request",
    "server_error",
    "timeout",
    "network",
    "bad_response",
]

# Errors that would fail every remaining case too, so a run should stop
FATAL_ERRORS: frozenset[ErrorKind] = frozenset({"unauthorized", "not_configured", "rate_limited"})


class Source(BaseModel):
    document: str | None
    passage: str
    url: str | None


class Retrieved(BaseModel):
    rank: int
    document: str | None
    passage: str


class Usage(BaseModel):
    input_tokens: int | None
    output_tokens: int | None


class Timings(BaseModel):
    retrieval: int
    generation: int


class AnswerResponse(BaseModel):
    answer: str | None
    sources: list[Source]
    retrieved: list[Retrieved]
    model: str | None
    usage: Usage
    timings_ms: Timings
    parse_error: bool


class HaloError(Exception):
    def __init__(self, kind: ErrorKind, detail: str, status: int | None = None):
        super().__init__(f"{kind}: {detail}")
        self.kind = kind
        self.detail = detail
        self.status = status


class Answer(BaseModel):
    response: AnswerResponse
    # Measured here, so it includes the network and Rails, not just Halo's own timings
    latency_ms: float


STATUS_ERRORS: dict[int, ErrorKind] = {
    401: "unauthorized",
    422: "bad_request",
    429: "rate_limited",
    502: "upstream_failed",
    503: "not_configured",
}


class HaloClient:
    def __init__(
        self, base_url: str, token: str, timeout: float = 60.0, transport: httpx.BaseTransport | None = None
    ):
        self._http = httpx.Client(
            base_url=base_url,
            headers={"Authorization": f"Bearer {token}"},
            timeout=timeout,
            transport=transport,
        )

    def ask(self, question: str, history: list[Message] | None = None) -> Answer:
        body = {"question": question, "history": [message.model_dump() for message in history or []]}
        started = time.perf_counter()
        try:
            response = self._http.post("/api/v1/answers", json=body)
        except httpx.TimeoutException as error:
            raise HaloError("timeout", str(error)) from error
        except httpx.TransportError as error:
            raise HaloError("network", str(error)) from error
        latency_ms = (time.perf_counter() - started) * 1000

        if response.status_code != 200:
            kind = STATUS_ERRORS.get(response.status_code, "server_error")
            raise HaloError(kind, response.text[:500], response.status_code)

        try:
            return Answer(
                response=AnswerResponse.model_validate_json(response.content), latency_ms=latency_ms
            )
        except ValidationError as error:
            raise HaloError("bad_response", str(error), response.status_code) from error

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
