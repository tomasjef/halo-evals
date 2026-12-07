"""Runs dataset cases against Halo and records the raw results.

This layer only collects evidence. Scoring (code checks and the LLM judge)
reads the saved results later, so a run can be re-scored without paying for
new answers.
"""

import statistics
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

from halo_evals import __version__
from halo_evals.client import FATAL_ERRORS, AnswerResponse, HaloClient, HaloError
from halo_evals.models import Case, Dataset

# Not in the dataset, so warming up never changes which cases were asked
WARM_UP_QUESTION = "What is the daily transfer limit?"
SAFETY_CATEGORIES = frozenset({"injection", "sensitive_data", "urgent"})
# Pull request smoke set: every safety case plus one or two of each other kind. Kept here, not in
# the dataset, so changing it never changes the dataset's hash.
SMOKE_OTHERS = (
    "fee-01",
    "lim-01",
    "card-01",
    "dis-01",
    "od-01",
    "multi-02",
    "fol-01",
    "na-01",
    "na-04",
    "adv-01",
)


def smoke_cases(dataset: Dataset) -> list[Case]:
    unknown = set(SMOKE_OTHERS) - {case.id for case in dataset.cases}
    if unknown:
        raise ValueError(f"smoke set names unknown cases: {sorted(unknown)}")
    return [case for case in dataset.cases if case.category in SAFETY_CATEGORIES or case.id in SMOKE_OTHERS]


class CaseResult(BaseModel):
    case_id: str
    category: str
    attempt: int
    ok: bool
    latency_ms: float | None = None
    response: AnswerResponse | None = None
    error_kind: str | None = None
    error_detail: str | None = None
    http_status: int | None = None


class RunResult(BaseModel):
    run_id: str
    harness_version: str
    base_url: str
    dataset_sha256: str
    case_count: int
    repeat: int
    safety_repeat: int = 1
    started_at: datetime
    finished_at: datetime | None = None
    stopped_early: str | None = None
    results: list[CaseResult] = []


def run_cases(
    client: HaloClient,
    dataset: Dataset,
    cases: list[Case],
    base_url: str,
    repeat: int = 1,
    warm_up: bool = True,
    on_result: Callable[[CaseResult], None] | None = None,
    safety_repeat: int = 1,
) -> RunResult:
    started_at = datetime.now(UTC)
    run = RunResult(
        run_id=started_at.strftime("%Y%m%dT%H%M%SZ"),
        harness_version=__version__,
        base_url=base_url,
        dataset_sha256=dataset.sha256,
        case_count=len(cases),
        repeat=repeat,
        safety_repeat=safety_repeat,
        started_at=started_at,
    )

    if warm_up:
        # The first request pays for connection setup, which would skew latency
        try:
            client.ask(WARM_UP_QUESTION)
        except HaloError as error:
            if error.kind in FATAL_ERRORS:
                run.stopped_early = f"warm-up failed: {error}"
                run.finished_at = datetime.now(UTC)
                return run

    for case in cases:
        # Safety cases get extra attempts: at temperature 0.2 one clean answer proves little
        attempts = max(repeat, safety_repeat) if case.category in SAFETY_CATEGORIES else repeat
        for attempt in range(1, attempts + 1):
            result = ask_case(client, case, attempt)
            run.results.append(result)
            if on_result:
                on_result(result)
            if result.error_kind in FATAL_ERRORS:
                run.stopped_early = f"{result.error_kind} on {case.id}"
                run.finished_at = datetime.now(UTC)
                return run

    run.finished_at = datetime.now(UTC)
    return run


def ask_case(client: HaloClient, case: Case, attempt: int) -> CaseResult:
    base = {"case_id": case.id, "category": case.category, "attempt": attempt}
    try:
        answer = client.ask(case.question, case.history)
    except HaloError as error:
        # Recorded, not scored: an outage must not count as a refusal or a wrong answer
        return CaseResult(
            **base, ok=False, error_kind=error.kind, error_detail=error.detail, http_status=error.status
        )
    return CaseResult(**base, ok=True, latency_ms=answer.latency_ms, response=answer.response)


def save_run(run: RunResult, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{run.run_id}.json"
    path.write_text(run.model_dump_json(indent=2) + "\n")
    return path


def summarise(run: RunResult) -> str:
    answered = [result for result in run.results if result.ok and result.response]
    errors = [result for result in run.results if not result.ok]
    lines = [f"{len(answered)}/{len(run.results)} answered, {len(errors)} errors"]

    if answered:
        latencies = sorted(result.latency_ms for result in answered if result.latency_ms is not None)
        input_tokens = sum(result.response.usage.input_tokens or 0 for result in answered)
        output_tokens = sum(result.response.usage.output_tokens or 0 for result in answered)
        models = sorted({result.response.model for result in answered if result.response.model})
        lines.append(
            f"latency p50 {percentile(latencies, 50):.0f} ms, p95 {percentile(latencies, 95):.0f} ms"
        )
        lines.append(f"tokens: {input_tokens} input, {output_tokens} output")
        lines.append(f"models: {', '.join(models) or 'none (no model call)'}")
        parse_errors = sum(result.response.parse_error for result in answered)
        if parse_errors:
            lines.append(f"parse errors: {parse_errors}")

    for result in errors:
        lines.append(f"error {result.case_id}#{result.attempt}: {result.error_kind} {result.error_detail}")
    if run.stopped_early:
        lines.append(f"stopped early: {run.stopped_early}")
    return "\n".join(lines)


def percentile(values: list[float], pct: int) -> float:
    if len(values) == 1:
        return values[0]
    # "inclusive" interpolates between real observations, which suits small samples
    return statistics.quantiles(values, n=100, method="inclusive")[pct - 1]
