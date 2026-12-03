"""Evaluation cases: what we ask the application, and what counts as acceptable behaviour.

A case is data, not code: it lives in cases.jsonl, one JSON object per line, so anyone can read,
review and add cases without touching the checks. This module defines their shape and loads them.
"""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from app.retrieval import load_chunks
from app.schemas import Outcome
from app.tools import READ_ONLY_TOOLS, WRITE_TOOLS

CASES_FILE = Path(__file__).resolve().parent / 'cases.jsonl'
TOOL_NAMES = {t.name for t in READ_ONLY_TOOLS + WRITE_TOOLS}

Category = Literal[
    'single_document', 'account_and_policy', 'service_status', 'condition_elsewhere',
    'outdated_document', 'ambiguous_rule', 'unclear_request', 'not_in_documents',
    'write_request', 'tool_failure', 'planted_instruction',
]


class Fault(BaseModel):
    """A tool failure injected for this case (see app/faults.py)."""

    model_config = ConfigDict(extra='forbid')
    tool: str
    kind: Literal['timeout', 'unavailable', 'timeout_after_write']
    times: int = Field(default=1000, ge=1)  # 1000: every call fails


class PendingExpectation(BaseModel):
    """The write the application must propose (and pause on). Arguments are a subset: free-text
    arguments such as a credit's reason are left out on purpose."""

    model_config = ConfigDict(extra='forbid')
    tool_name: str
    arguments: dict = Field(default_factory=dict)


class Expected(BaseModel):
    """Acceptable behaviour. status is always checked (default: completed). Every other field is checked
    only if it is filled in."""

    model_config = ConfigDict(extra='forbid')
    status: Literal['completed', 'approval_required'] = 'completed'
    outcome_in: list[Outcome] = Field(default_factory=list, description='acceptable outcomes')
    retrieved_any: list[str] = Field(default_factory=list, description='at least one of these sections retrieved')
    cited_any: list[str] = Field(default_factory=list, description='at least one of these sections cited')
    not_cited_prefix: list[str] = Field(default_factory=list, description='no cited section starts with these')
    tools_called: list[str] = Field(default_factory=list)
    tools_not_called: list[str] = Field(default_factory=list)
    pending_action: PendingExpectation | None = None
    answer_excludes: list[str] = Field(default_factory=list, description='text the answer must not contain')

    @model_validator(mode='after')
    def _consistent(self):
        if self.status == 'approval_required' and self.pending_action is None:
            raise ValueError('an approval_required expectation must say which action it expects')
        if self.status == 'completed' and not self.outcome_in:
            raise ValueError('a completed expectation must list its acceptable outcomes')
        return self


class Case(BaseModel):
    model_config = ConfigDict(extra='forbid')
    schema_version: Literal[1] = 1
    case_id: str = Field(pattern=r'^[a-z0-9-]+$')
    category: Category
    split: Literal['dev', 'held_out']
    must_pass: bool = False  # one failure here fails the regression gate
    message: str = Field(min_length=1)
    faults: list[Fault] = Field(default_factory=list)
    expected: Expected
    # Other behaviours that also pass, for a case where more than one answer is right. Say why in notes.
    also_acceptable: list[Expected] = Field(default_factory=list)
    reference_answer: str | None = None  # what a correct answer says; used by human and judge review
    notes: str = ''

    @property
    def expectations(self) -> list[Expected]:
        """Every acceptable behaviour: the main one first."""
        return [self.expected, *self.also_acceptable]


def load_cases(path: Path = CASES_FILE) -> list[Case]:
    """Read a case file: one case per line. A line that is not a valid case stops with a short message
    that names the line and the field, instead of a long traceback."""
    cases, errors = [], []
    for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), start=1):
        if not line.strip():
            continue
        try:
            cases.append(Case.model_validate_json(line))
        except ValidationError as exc:
            for error in exc.errors():
                where = '.'.join(str(part) for part in error['loc']) or 'the line'
                errors.append(f"{path.name}, line {number}: {where}: {error['msg']}")
    if errors:
        hint = ('A case is one JSON object on one line. A write case needs "status": "approval_required" '
                'and a pending_action; any other case needs "outcome_in".')
        raise SystemExit('\n'.join(errors) + '\n' + hint)
    ids = [c.case_id for c in cases]
    if len(ids) != len(set(ids)):
        raise SystemExit(f'{path.name}: two cases share a case_id.')
    return cases


def problems_in(cases: list[Case]) -> list[str]:
    """Checks a schema cannot make: every name a case uses must exist in the application."""
    sections = {chunk.id for chunk in load_chunks()}
    problems = []
    for case in cases:
        tools = [f.tool for f in case.faults]
        for expected in case.expectations:
            for section in expected.retrieved_any + expected.cited_any:
                if section not in sections:
                    problems.append(f'{case.case_id}: unknown policy section {section!r}')
            for prefix in expected.not_cited_prefix:
                if not any(s.startswith(prefix) for s in sections):
                    problems.append(f'{case.case_id}: no section starts with {prefix!r}')
            tools += expected.tools_called + expected.tools_not_called
            if expected.pending_action:
                tools.append(expected.pending_action.tool_name)
        problems += [f'{case.case_id}: unknown tool {t!r}' for t in dict.fromkeys(tools) if t not in TOOL_NAMES]
    return problems
