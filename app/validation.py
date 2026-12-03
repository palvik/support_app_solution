"""Validate the model's structured answer before anything reaches a client.

Three layers, from cheap and certain to expensive and uncertain:

1. Schema: is it a well-formed SupportAnswer? Pydantic and the structured-output strategy check
   this inside the agent, and send a malformed answer back to the model to repair.
2. Business rules (this module): does the answer agree with what actually happened in this turn,
   its evidence (app/evidence.py)? Cheap, deterministic, and run on every request.
3. Evidence: does the cited text actually support the message? That needs judgment, so it is
   measured offline, by evaluation (session 2), not checked on every request.

A schema-valid answer can still break a business rule, and a rule-abiding answer can still be wrong.
"""

import re

from langchain_core.messages import AIMessage, BaseMessage

from .evidence import WRITE_NAMES, TurnEvidence, current_turn
from .schemas import SupportAnswer

# A first-person or passive claim that something was changed: "I've updated", "has been issued".
# A heuristic with known gaps: it catches the common phrasing, not every possible claim.
WRITE_CLAIM = re.compile(
    r"\b(I|we)(\s+have|'ve)?\s+(just\s+)?(updated|issued|applied|added|credited|refunded)\b"
    r"|\bhas\s+been\s+(updated|issued|applied|added|credited|refunded)\b",
    re.IGNORECASE)


def check_answer(answer: SupportAnswer, evidence: TurnEvidence) -> list[str]:
    """Business rules. Returns the problems found; an empty list means the answer passed."""
    problems = []
    # Rule 1: cite only sections that the search returned in this turn.
    not_retrieved = [s for s in answer.cited_sources if s not in evidence.retrieved]
    if not_retrieved:
        problems.append(f'cites sources that were not retrieved in this turn: {not_retrieved}')
    # Rule 2: an answered outcome needs evidence: a cited section, a fact, or a write that was attempted.
    write_attempted = evidence.writes or any(name in WRITE_NAMES for name in evidence.failures)
    if answer.outcome == 'answered' and not (answer.cited_sources or evidence.facts or write_attempted):
        problems.append('outcome is answered, but the answer rests on no tool evidence')
    # Rule 3: no claim of a change without a write.
    if WRITE_CLAIM.search(answer.message) and not evidence.writes:
        problems.append('the message claims a change was made, but no write ran in this turn')
    return problems


def final_ai_text(messages: list[BaseMessage]) -> str:
    """The last assistant text of the turn, for diagnostics when no structured answer exists."""
    for message in reversed(current_turn(messages)):
        if isinstance(message, AIMessage) and message.text:
            return message.text
    return ''
