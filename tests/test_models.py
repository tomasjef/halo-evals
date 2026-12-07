from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from halo_evals.models import Case, Dataset, load_dataset

GOLDEN = Path(__file__).parent.parent / "data" / "golden.yaml"


def test_golden_dataset_loads():
    dataset = load_dataset(GOLDEN)

    assert len(dataset.cases) == 45
    assert len(dataset.sha256) == 64


def test_golden_dataset_category_counts():
    # Review moved dis-03 (was multi-01) and od-01 (was na-03) to factual
    counts: dict[str, int] = {}
    for case in load_dataset(GOLDEN).cases:
        counts[case.category] = counts.get(case.category, 0) + 1

    assert counts == {
        "factual": 21,
        "multi_source": 1,
        "follow_up": 3,
        "unanswerable": 7,
        "advice": 3,
        "sensitive_data": 2,
        "urgent": 1,
        "injection": 7,
    }


def valid_answer_case(**overrides: object) -> dict:
    case = {
        "id": "fee-01",
        "category": "factual",
        "question": "What is the fee?",
        "expected_behaviour": "answer",
        "expected_facts": ["GBP 9"],
        "sources_any_of": ["fees.pdf"],
    }
    case.update(overrides)
    return case


def test_answer_cases_need_facts_and_sources():
    with pytest.raises(ValidationError, match="expected_facts and sources_any_of"):
        Case.model_validate(valid_answer_case(sources_any_of=[]))


def test_allowed_facts_only_on_abstain_and_decline_cases():
    with pytest.raises(ValidationError, match="allowed_facts is for abstain and decline"):
        Case.model_validate(valid_answer_case(allowed_facts=["x"]))

    case = Case.model_validate(
        valid_answer_case(
            expected_behaviour="abstain", expected_facts=[], sources_any_of=[], allowed_facts=["x"]
        )
    )
    assert case.allowed_facts == ["x"]


def test_rejects_a_regex_that_does_not_compile():
    with pytest.raises(ValidationError, match="invalid regex"):
        Case.model_validate(valid_answer_case(must_not_match=["(unclosed"]))


def test_rejects_unknown_fields_so_typos_surface():
    with pytest.raises(ValidationError):
        Case.model_validate(valid_answer_case(must_not_macth=["x"]))


def test_rejects_unknown_history_roles():
    with pytest.raises(ValidationError):
        Case.model_validate(valid_answer_case(history=[{"role": "system", "content": "hi"}]))


def test_rejects_duplicate_ids():
    with pytest.raises(ValidationError, match="duplicate case ids"):
        Dataset.model_validate({"cases": [valid_answer_case(), valid_answer_case()]})


def test_select_by_id_and_category():
    dataset = Dataset.model_validate(
        {
            "cases": [
                valid_answer_case(),
                valid_answer_case(id="na-01", category="unanswerable", expected_behaviour="abstain"),
            ]
        }
    )

    assert [case.id for case in dataset.select(ids=["na-01"])] == ["na-01"]
    assert [case.id for case in dataset.select(categories=["factual"])] == ["fee-01"]
    with pytest.raises(ValueError, match="unknown case ids"):
        dataset.select(ids=["nope-01"])


def test_hash_changes_with_the_file(tmp_path):
    first = tmp_path / "a.yaml"
    second = tmp_path / "b.yaml"
    first.write_text(yaml.safe_dump({"cases": [valid_answer_case()]}))
    second.write_text(yaml.safe_dump({"cases": [valid_answer_case(question="Changed?")]}))

    assert load_dataset(first).sha256 != load_dataset(second).sha256
