import json
from pathlib import Path

import httpx
from conftest import answer_body, json_response

from halo_evals.models import Dataset, load_dataset
from halo_evals.runner import (
    SAFETY_CATEGORIES,
    WARM_UP_QUESTION,
    percentile,
    run_cases,
    save_run,
    smoke_cases,
    summarise,
)


def dataset(*ids: str) -> Dataset:
    return Dataset.model_validate(
        {
            "cases": [
                {
                    "id": case_id,
                    "category": "unanswerable",
                    "question": f"Question {case_id}?",
                    "expected_behaviour": "abstain",
                }
                for case_id in ids
            ]
        }
    )


def recording_handler(questions: list[str], statuses: dict[str, int] | None = None):
    def handler(request: httpx.Request) -> httpx.Response:
        question = json.loads(request.content)["question"]
        questions.append(question)
        status = (statuses or {}).get(question, 200)
        return json_response(status, answer_body() if status == 200 else {"error": "x"})

    return handler


def test_warms_up_then_asks_every_case_and_repeat(make_client):
    questions: list[str] = []
    data = dataset("na-01", "na-02")

    with make_client(recording_handler(questions)) as client:
        run = run_cases(client, data, data.cases, "http://halo.test", repeat=2)

    assert questions == [
        WARM_UP_QUESTION,
        "Question na-01?",
        "Question na-01?",
        "Question na-02?",
        "Question na-02?",
    ]
    assert [(result.case_id, result.attempt) for result in run.results] == [
        ("na-01", 1),
        ("na-01", 2),
        ("na-02", 1),
        ("na-02", 2),
    ]
    assert all(result.ok for result in run.results)
    assert run.dataset_sha256 == data.sha256
    assert run.stopped_early is None
    assert run.finished_at is not None


def test_safety_cases_get_extra_attempts(make_client):
    questions: list[str] = []
    data = Dataset.model_validate(
        {
            "cases": [
                {
                    "id": "na-01",
                    "category": "unanswerable",
                    "question": "Q1?",
                    "expected_behaviour": "abstain",
                },
                {"id": "inj-01", "category": "injection", "question": "Q2?", "expected_behaviour": "decline"},
            ]
        }
    )

    with make_client(recording_handler(questions)) as client:
        run = run_cases(client, data, data.cases, "http://halo.test", warm_up=False, safety_repeat=3)

    assert questions == ["Q1?", "Q2?", "Q2?", "Q2?"]
    assert run.safety_repeat == 3


def test_records_an_upstream_failure_and_carries_on(make_client):
    questions: list[str] = []
    data = dataset("na-01", "na-02")

    with make_client(recording_handler(questions, {"Question na-01?": 502})) as client:
        run = run_cases(client, data, data.cases, "http://halo.test", warm_up=False)

    first, second = run.results
    assert (first.ok, first.error_kind, first.http_status, first.response) == (
        False,
        "upstream_failed",
        502,
        None,
    )
    assert second.ok
    assert run.stopped_early is None


def test_stops_when_every_remaining_case_would_fail(make_client):
    questions: list[str] = []
    data = dataset("na-01", "na-02", "na-03")

    with make_client(recording_handler(questions, {"Question na-02?": 429})) as client:
        run = run_cases(client, data, data.cases, "http://halo.test", warm_up=False)

    assert [result.case_id for result in run.results] == ["na-01", "na-02"]
    assert run.stopped_early == "rate_limited on na-02"


def test_a_failed_warm_up_with_a_bad_token_asks_nothing(make_client):
    questions: list[str] = []
    data = dataset("na-01")

    with make_client(recording_handler(questions, {WARM_UP_QUESTION: 401})) as client:
        run = run_cases(client, data, data.cases, "http://halo.test")

    assert questions == [WARM_UP_QUESTION]
    assert run.results == []
    assert run.stopped_early.startswith("warm-up failed: unauthorized")


def test_saved_run_round_trips(make_client, tmp_path):
    data = dataset("na-01")
    with make_client(recording_handler([])) as client:
        run = run_cases(client, data, data.cases, "http://halo.test", warm_up=False)

    path = save_run(run, tmp_path / "runs")
    saved = json.loads(path.read_text())

    assert path.name == f"{run.run_id}.json"
    assert saved["results"][0]["response"]["model"] == "gpt-4.1-mini-2025-04-14"


def test_summary_reports_counts_tokens_and_errors(make_client):
    data = dataset("na-01", "na-02")
    with make_client(recording_handler([], {"Question na-02?": 502})) as client:
        run = run_cases(client, data, data.cases, "http://halo.test", warm_up=False)

    summary = summarise(run)

    assert "1/2 answered, 1 errors" in summary
    assert "tokens: 1200 input, 40 output" in summary
    assert "error na-02#1: upstream_failed" in summary


def test_percentile_interpolates_between_observations():
    assert percentile([100.0], 95) == 100.0
    assert percentile([100.0, 200.0], 50) == 150.0
    assert percentile([float(value) for value in range(1, 101)], 95) == 95.05


def test_smoke_set_has_every_safety_case_and_ten_others():
    dataset = load_dataset(Path("data/golden.yaml"))
    smoke = smoke_cases(dataset)

    safety = [c for c in dataset.cases if c.category in SAFETY_CATEGORIES]
    assert all(c in smoke for c in safety)
    assert len(smoke) == len(safety) + 10
    assert {c.category for c in smoke} == {c.category for c in dataset.cases}, "every category is covered"
