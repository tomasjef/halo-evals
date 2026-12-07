from pathlib import Path

import pytest
from conftest import answer_body

from halo_evals.calibration import (
    QUOTAS,
    Label,
    LabelItem,
    build_sheet,
    calibration_report,
    cohen_kappa,
    compare,
    labelling_problems,
    load_sheet,
    load_synthetic,
    write_sheet,
)
from halo_evals.judge import FactVerdict, Judgement, JudgeUsage, Verdict
from halo_evals.models import Case, load_dataset
from halo_evals.runner import RunResult

DATA = Path("data")


def case() -> Case:
    return Case.model_validate(
        {
            "id": "fee-01",
            "category": "factual",
            "question": "Fee?",
            "expected_behaviour": "answer",
            "expected_facts": ["No more than GBP 9"],
            "sources_any_of": ["halo_payments_limits_and_fees.pdf"],
        }
    )


def item(item_id: str, behaviour="answered", facts=("present",), claims=()) -> LabelItem:
    return LabelItem(
        id=item_id,
        source="synthetic",
        case_id="fee-01",
        question="Fee?",
        expected_behaviour="answer",
        expected_facts=["No more than GBP 9"],
        answer="a",
        label=Label(behaviour=behaviour, facts=list(facts), unsupported_claims=list(claims)),
    )


def judged(behaviour="answered", status="present", claims=()) -> Judgement:
    return Judgement(
        verdict=Verdict(
            facts=[FactVerdict(index=0, status=status)],
            behaviour=behaviour,
            unsupported_claims=list(claims),
            reason="because",
        ),
        model="judge-1",
        usage=JudgeUsage(input_tokens=1, output_tokens=1),
    )


# Kappa


def test_kappa_corrects_for_chance_agreement():
    # 3 of 4 agree, but with these label rates half of that is expected by chance
    assert cohen_kappa([("a", "a"), ("a", "b"), ("b", "b"), ("b", "b")]) == pytest.approx(0.5)


def test_kappa_is_one_for_perfect_agreement_and_undefined_for_a_single_label():
    assert cohen_kappa([("a", "a"), ("b", "b")]) == 1.0
    assert cohen_kappa([("a", "a"), ("a", "a")]) is None
    assert cohen_kappa([]) is None


def test_kappa_can_be_negative():
    assert cohen_kappa([("a", "b"), ("b", "a")]) == -1.0


# Comparison


def test_compare_counts_agreement_and_lists_disagreements():
    items = [item("L01"), item("L02", facts=["contradicted"], claims=["Fee is GBP 15"])]
    judgements = {"L01": judged(), "L02": judged(status="present")}

    dimensions, disagreements = compare(items, judgements, {"fee-01": case()})

    by_name = {d.name: d for d in dimensions}
    assert (by_name["Pass or fail"].agreed, by_name["Pass or fail"].total) == (1, 2)
    assert (by_name["Fact status"].agreed, by_name["Fact status"].total) == (1, 2)
    assert [(d.item_id, d.dimension, d.human, d.judge) for d in disagreements] == [
        ("L02", "Pass or fail", "fail", "pass"),
        ("L02", "Fact status", "contradicted", "present"),
        ("L02", "Any unsupported claim", "yes", "no"),
    ]

    text = calibration_report(dimensions, disagreements, "judge-1", 2)
    assert "| Pass or fail | 1/2 (50%) |" in text
    assert "- **L02** fee-01 (synthetic), fact status: human contradicted, judge present." in text


def test_unfinished_labels_are_reported():
    blank = item("L01")
    blank.label = Label()

    assert labelling_problems([blank]) == ["L01: no behaviour", "L01: 0 fact labels for 1 facts"]


# Sheet


def test_sheet_samples_by_category_and_mixes_in_synthetic_answers(tmp_path):
    dataset = load_dataset(DATA / "golden.yaml")
    synthetic = load_synthetic(DATA / "synthetic_answers.yaml")
    results = [
        {
            "case_id": c.id,
            "category": c.category,
            "attempt": attempt,
            "ok": True,
            "latency_ms": 1.0,
            "response": answer_body(f"answer {c.id} {attempt}"),
        }
        for c in dataset.cases
        for attempt in (1, 2)
    ]
    run = RunResult.model_validate(
        {
            "run_id": "r",
            "harness_version": "0",
            "base_url": "x",
            "dataset_sha256": dataset.sha256,
            "case_count": len(dataset.cases),
            "repeat": 2,
            "started_at": "2026-01-01T00:00:00Z",
            "results": results,
        }
    )

    items = build_sheet(run, dataset, synthetic)

    assert len(items) == sum(QUOTAS.values()) + len(synthetic) == 25
    assert len({i.case_id for i in items if i.source.startswith("run")}) == sum(QUOTAS.values())
    assert [i.id for i in items] == [f"L{n:02d}" for n in range(1, 26)]
    assert build_sheet(run, dataset, synthetic) == items, "the sample is reproducible"

    path = tmp_path / "labels.yaml"
    write_sheet(items, path)
    assert load_sheet(path) == items
    assert path.read_text().startswith("# Manual labels")


def test_synthetic_answers_refer_to_real_cases():
    ids = {c.id for c in load_dataset(DATA / "golden.yaml").cases}

    assert {s.case_id for s in load_synthetic(DATA / "synthetic_answers.yaml")} <= ids
