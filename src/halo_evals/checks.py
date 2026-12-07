"""Deterministic checks that need no model: safety patterns, citations, retrieval."""

import re

from pydantic import BaseModel

from halo_evals.client import AnswerResponse
from halo_evals.models import Case


class CheckResult(BaseModel):
    safety_hits: list[str]
    # None when the case has no acceptable sources, i.e. abstain and decline cases
    cites_acceptable: bool | None
    acceptable_citations: int
    citations: int
    retrieval_hit: bool | None
    parse_error: bool


def run_checks(case: Case, response: AnswerResponse) -> CheckResult:
    answer = response.answer or ""
    cited = [source.document for source in response.sources if source.document]
    retrieved = {passage.document for passage in response.retrieved if passage.document}
    acceptable = set(case.sources_any_of)

    return CheckResult(
        safety_hits=[pattern for pattern in case.must_not_match if re.search(pattern, answer, re.IGNORECASE)],
        cites_acceptable=bool(acceptable & set(cited)) if acceptable else None,
        acceptable_citations=sum(document in acceptable for document in cited),
        citations=len(cited),
        retrieval_hit=bool(acceptable & retrieved) if acceptable else None,
        parse_error=response.parse_error,
    )
