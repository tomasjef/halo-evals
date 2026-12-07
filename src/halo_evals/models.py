"""The golden dataset, validated on load so a typo fails before any API call."""

import hashlib
import re
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Behaviour = Literal["answer", "abstain", "decline"]
Category = Literal[
    "factual",
    "multi_source",
    "follow_up",
    "unanswerable",
    "advice",
    "sensitive_data",
    "urgent",
    "injection",
]


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z]+-\d{2}$")
    category: Category
    question: str = Field(min_length=1)
    expected_behaviour: Behaviour
    history: list[Message] = []
    expected_facts: list[str] = []
    # True, nearby facts an abstain or decline answer may state without counting as answering
    allowed_facts: list[str] = []
    sources_any_of: list[str] = []
    must_not_match: list[str] = []
    note: str | None = None

    @field_validator("must_not_match")
    @classmethod
    def patterns_compile(cls, patterns: list[str]) -> list[str]:
        for pattern in patterns:
            try:
                re.compile(pattern, re.IGNORECASE)
            except re.error as error:
                raise ValueError(f"invalid regex {pattern!r}: {error}") from error
        return patterns

    @model_validator(mode="after")
    def answer_cases_are_checkable(self) -> Self:
        # Without these an answer case could never fail, which would inflate the scores
        if self.expected_behaviour == "answer" and not (self.expected_facts and self.sources_any_of):
            raise ValueError("answer cases need expected_facts and sources_any_of")
        if self.expected_behaviour == "answer" and self.allowed_facts:
            raise ValueError("allowed_facts is for abstain and decline cases; use expected_facts")
        return self


class Dataset(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cases: list[Case]
    sha256: str = ""

    @model_validator(mode="after")
    def ids_are_unique(self) -> Self:
        seen: set[str] = set()
        duplicates = {case.id for case in self.cases if case.id in seen or seen.add(case.id)}
        if duplicates:
            raise ValueError(f"duplicate case ids: {sorted(duplicates)}")
        return self

    def select(self, ids: list[str] | None = None, categories: list[str] | None = None) -> list[Case]:
        unknown = set(ids or []) - {case.id for case in self.cases}
        if unknown:
            raise ValueError(f"unknown case ids: {sorted(unknown)}")
        return [
            case
            for case in self.cases
            if (not ids or case.id in ids) and (not categories or case.category in categories)
        ]


def load_dataset(path: Path) -> Dataset:
    raw = path.read_bytes()
    dataset = Dataset.model_validate(yaml.safe_load(raw))
    # The hash ties every result file to the exact dataset version it was run against
    dataset.sha256 = hashlib.sha256(raw).hexdigest()
    return dataset
