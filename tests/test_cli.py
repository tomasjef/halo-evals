import json
from datetime import UTC, datetime
from pathlib import Path

from conftest import answer_body

from halo_evals.cli import main
from halo_evals.client import AnswerResponse
from halo_evals.models import load_dataset
from halo_evals.runner import CaseResult, RunResult, save_run

DATASET = "data/golden.yaml"


def saved_run(tmp_path, sha256: str | None = None):
    dataset = load_dataset(Path(DATASET))
    case = next(c for c in dataset.cases if c.expected_behaviour == "answer")
    now = datetime.now(UTC)
    body = answer_body("x", sources=[{"document": case.sources_any_of[0], "passage": "p", "url": None}])
    run = RunResult(
        run_id="20260101T000000Z",
        harness_version="0",
        base_url="http://halo.test",
        dataset_sha256=sha256 or dataset.sha256,
        case_count=1,
        repeat=1,
        started_at=now,
        finished_at=now,
        results=[
            CaseResult(
                case_id=case.id,
                category=case.category,
                attempt=1,
                ok=True,
                latency_ms=900.0,
                response=AnswerResponse.model_validate(body),
            )
        ],
    )
    return save_run(run, tmp_path / "runs")


def test_score_without_a_judge_writes_json_and_markdown(tmp_path, capsys):
    run_file = saved_run(tmp_path)

    code = main(
        ["score", str(run_file), "--dataset", DATASET, "--no-judge", "--out", str(tmp_path / "scored")]
    )

    assert code == 0
    scored = json.loads((tmp_path / "scored" / "20260101T000000Z.json").read_text())
    assert scored["judge_model"] is None
    assert len(scored["scores"]) == 1
    assert "| Source accuracy | 1/1 (100%) |" in (tmp_path / "scored" / "20260101T000000Z.md").read_text()
    assert "Judge: none (code checks only)." in capsys.readouterr().out


def test_score_refuses_a_run_from_another_dataset(tmp_path, capsys):
    run_file = saved_run(tmp_path, sha256="b" * 64)

    code = main(
        ["score", str(run_file), "--dataset", DATASET, "--no-judge", "--out", str(tmp_path / "scored")]
    )

    assert code == 2
    assert "Dataset changed since the run" in capsys.readouterr().err
    assert not (tmp_path / "scored").exists()


def test_score_needs_a_judge_model(tmp_path, capsys):
    config = tmp_path / "config.toml"
    config.write_text('[judge]\nmodel = ""\n')

    code = main(["score", str(saved_run(tmp_path)), "--dataset", DATASET, "--config", str(config)])

    assert code == 2
    assert "No judge model" in capsys.readouterr().err
