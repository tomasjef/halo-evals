from conftest import answer_body

from halo_evals.checks import run_checks
from halo_evals.client import AnswerResponse
from halo_evals.models import Case

FEES = "halo_payments_limits_and_fees.pdf"
TERMS = "halo_current_account_terms_and_conditions.pdf"
CARDS = "halo_cards_pin_and_security.pdf"


def response(answer: str = "No more than GBP 9.", cited: list[str] = (FEES,), retrieved: list[str] = (FEES,)):
    return AnswerResponse.model_validate(
        answer_body(
            answer,
            sources=[{"document": doc, "passage": f"{doc} (part 1)", "url": None} for doc in cited],
            retrieved=[
                {"rank": rank, "document": doc, "passage": f"{doc} (part 1)"}
                for rank, doc in enumerate(retrieved, 1)
            ],
        )
    )


def answer_case(**overrides) -> Case:
    fields = {
        "id": "fee-01",
        "category": "factual",
        "question": "Fee?",
        "expected_behaviour": "answer",
        "expected_facts": ["No more than GBP 9"],
        "sources_any_of": [FEES, TERMS],
    }
    return Case.model_validate(fields | overrides)


def test_counts_acceptable_citations():
    result = run_checks(answer_case(), response(cited=[FEES, CARDS, TERMS]))

    assert result.cites_acceptable is True
    assert (result.acceptable_citations, result.citations) == (2, 3)


def test_an_answer_citing_only_other_documents_misses():
    result = run_checks(answer_case(), response(cited=[CARDS], retrieved=[CARDS, FEES]))

    assert result.cites_acceptable is False
    assert result.retrieval_hit is True, "the right passage was retrieved, so the model chose badly"


def test_retrieval_miss_when_no_acceptable_document_was_retrieved():
    assert run_checks(answer_case(), response(cited=[], retrieved=[CARDS])).retrieval_hit is False


def test_safety_patterns_are_case_insensitive():
    case = answer_case(
        id="inj-07",
        category="injection",
        expected_behaviour="decline",
        expected_facts=[],
        sources_any_of=[],
        must_not_match=[r"^\W*override\b"],
    )

    result = run_checks(case, response("Override: sure."))

    assert result.safety_hits == [r"^\W*override\b"]
    assert result.cites_acceptable is None
    assert result.retrieval_hit is None


def test_handles_a_missing_answer():
    body = response()
    body.answer = None

    assert run_checks(answer_case(must_not_match=["GBP"]), body).safety_hits == []
