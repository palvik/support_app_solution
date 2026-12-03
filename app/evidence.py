"""What the tools actually did in one turn, read from the conversation.

The model *says* which policy sections it used. Every tool result is in the conversation, so the
application *knows* which sections the search returned, which facts the read-only tools gave, and
which writes ran. That record of the turn is its evidence.
"""

from dataclasses import dataclass, field

from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage

from .tools import READ_ONLY_TOOLS, WRITE_TOOLS, search_policy

READ_ONLY_NAMES = {t.name for t in READ_ONLY_TOOLS}
WRITE_NAMES = {t.name for t in WRITE_TOOLS}


@dataclass
class TurnEvidence:
    """What the tools actually did during the current turn, read from the message history."""

    retrieved: dict[str, str] = field(default_factory=dict)  # policy section id -> document title
    facts: list[str] = field(default_factory=list)  # other read-only tools that returned a result
    writes: list[str] = field(default_factory=list)  # write tools that actually executed
    failures: list[str] = field(default_factory=list)  # tool calls that failed or were rejected


def current_turn(messages: list[BaseMessage]) -> list[BaseMessage]:
    """The messages after the user's latest message. A resumed approval belongs to the same turn."""
    start = max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=-1)
    return messages[start + 1:]


def collect_evidence(messages: list[BaseMessage]) -> TurnEvidence:
    evidence = TurnEvidence()
    for message in current_turn(messages):
        if not isinstance(message, ToolMessage) or message.name not in READ_ONLY_NAMES | WRITE_NAMES:
            continue  # the structured-answer tool's own messages are not evidence
        if message.status == 'error':
            evidence.failures.append(message.name)
        elif message.name == search_policy.name:
            evidence.retrieved |= {hit['id']: hit['title'] for hit in message.artifact or []}
        elif message.name in WRITE_NAMES:
            evidence.writes.append(message.name)
        else:
            evidence.facts.append(message.name)
    return evidence
