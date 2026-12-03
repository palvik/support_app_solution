"""Application contracts: what clients may send and what they receive.

Most of these are application schemas: they constrain the external software contract.
One is different: SupportAnswer is an LLM structured-output schema (Module 3), which constrains
what the model generates. LangChain checks its shape as the model writes it.
The service then checks it against the turn's evidence, before anything reaches a client.
"""

import re
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

# --- Chat -----------------------------------------------------------------------------


class ChatRequest(BaseModel):
    """A user message, optionally continuing a conversation the server started."""

    # Reject unknown fields: a typo such as "threadId" must not silently start a new conversation.
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)

    message: str = Field(min_length=1, max_length=4000)
    thread_id: str | None = Field(
        default=None, min_length=1, max_length=100,
        description='Omit to start a conversation. To continue, send a thread_id the server returned.',
    )


# --- The model's structured answer (Module 8) ---------------------------------------------
# An LLM output schema, not an API contract: the agent must finish every turn by filling it in.
# Its field descriptions are part of the prompt the model sees.

Outcome = Literal['answered', 'clarify', 'cannot_answer', 'needs_human']

# A policy section id: document id, '#', section slug (app/retrieval.py), e.g. refunds#annual-plans.
SECTION_ID = re.compile(r'[a-z0-9-]+#[a-z0-9-]+')


class SupportAnswer(BaseModel):
    """Your final answer for this turn. Call this exactly once, after any other tools."""

    message: str = Field(min_length=1, max_length=2000,
                         description='The reply to the user, in plain language.')
    outcome: Outcome = Field(description=(
        'answered: the message answers from tool evidence. '
        'clarify: the request is too unclear; the message asks one short question. '
        'cannot_answer: the evidence does not answer the question; the message says so. '
        'needs_human: a person must handle this (for example a refund or a security concern).'))
    cited_sources: list[str] = Field(default_factory=list, description=(
        'The id of every policy section the message relies on, exactly as search_policy returned it.'))

    @field_validator('cited_sources')
    @classmethod
    def _bare_ids(cls, cited: list[str]) -> list[str]:
        """Read a harmless variation of an id as the id itself.

        search_policy shows each section as `[plans#plans] Plans and pricing > Plans`, and models
        sometimes copy that whole line. The id inside is what matters; tolerating the wrapping here,
        where the answer enters the application, keeps the business rule strict about which
        sections were retrieved. Text with no id in it is kept as it is, so the rule still rejects it."""
        ids = [match.group(0) if (match := SECTION_ID.search(item)) else item for item in cited]
        return list(dict.fromkeys(ids))  # the same section cited twice counts once


# --- Chat responses ----------------------------------------------------------------------------


class SourceRef(BaseModel):
    """A policy section the answer relies on."""

    id: str
    title: str


class CompletedResponse(BaseModel):
    """The agent finished this turn with a final answer."""

    status: Literal['completed'] = 'completed'
    thread_id: str
    message: str
    # Module 8: both fields are additive, so a Module 7 client that ignores them keeps working.
    outcome: Outcome = Field(description='answered, clarify, cannot_answer or needs_human.')
    sources: list[SourceRef] = Field(default_factory=list,
                                     description='The policy sections the answer relies on.')
    run_id: str | None = Field(default=None, description='Quote this ID when reporting a problem with this answer.')


# --- Human approval (Module 7, §11 and its Exercise 3) ---------------------------------


class PendingAction(BaseModel):
    """A write the agent proposed. Nothing has changed yet."""

    tool_name: str
    arguments: dict[str, Any]
    description: str | None = None
    allowed_decisions: list[Literal['approve', 'reject']]


class ApprovalRequiredResponse(BaseModel):
    """The run paused before a write. The client must collect a decision."""

    status: Literal['approval_required'] = 'approval_required'
    thread_id: str
    pending_actions: list[PendingAction] = Field(
        min_length=1,
        description='Send one decision per action, in this order, to POST /threads/{thread_id}/decisions.',
    )
    run_id: str | None = Field(default=None, description='Quote this ID when reporting a problem with this request.')


# `status` tells the client which shape it received; the discriminator publishes that rule in OpenAPI.
AgentResponse = Annotated[CompletedResponse | ApprovalRequiredResponse, Field(discriminator='status')]


class HumanDecision(BaseModel):
    model_config = ConfigDict(extra='forbid')

    type: Literal['approve', 'reject']
    message: str | None = Field(
        default=None, max_length=1000, description='Optional reason, passed to the agent on reject.'
    )


class DecisionRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')

    decisions: list[HumanDecision] = Field(
        min_length=1, description='Exactly one decision per pending action, in the returned order.'
    )


# --- Errors ---------------------------------------------------------------------------------


class ErrorDetail(BaseModel):
    """Where a request failed validation. The submitted value is deliberately left out."""

    location: list[str | int]
    message: str
    type: str


class ErrorResponse(BaseModel):
    """Every error this API returns has this shape."""

    error: str = Field(description='Stable machine-readable code, for example thread_not_found.')
    message: str = Field(description='Explanation that is safe to show a person.')
    details: list[ErrorDetail] | None = None
