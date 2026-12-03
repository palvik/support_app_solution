"""Domain capabilities: demo support data and the tools the agent may call.

Nothing here knows about FastAPI, HTTP status codes, request models or clients.
The data lives in memory: classroom domain storage, reset on every restart.

Module 8 changes: search_policy searches the policy library (app/retrieval.py) instead of
returning one of four fixed strings.
"""

import hashlib
from typing import Literal

from langchain.tools import tool

from .faults import next_fault, raise_if_planned
from .retrieval import get_index

CUSTOMERS = {
    'C-1001': {'name': 'Maya Chen', 'plan': 'Pro', 'status': 'active', 'renewal': '2026-09-03'},
    'C-1002': {'name': 'Noah Levi', 'plan': 'Starter', 'status': 'past_due', 'renewal': '2026-08-20'},
}

SERVICE_STATUS = {
    'billing': 'operational',
    'authentication': 'operational',
    'api': 'degraded in eu-west',
}

ServiceName = Literal['billing', 'authentication', 'api']

# Every executed write is recorded here, so a demo or test can see whether it happened.
AUDIT_LOG: list[dict] = []
# Idempotency: the keys of ticket notes already written. Writing the same note twice is a no-op.
APPLIED_WRITES: set[str] = set()


# --- Read-only tools: gather evidence; safe to run without a human -----------------


@tool
def lookup_customer(customer_id: str) -> dict:
    """Return demo account information for a customer ID such as C-1002."""
    raise_if_planned('lookup_customer')
    return CUSTOMERS.get(customer_id, {'error': 'customer_not_found'})


def make_search_policy(k: int = 3, *, show_status: bool = False, exclude_superseded: bool = False,
                       stemming: bool = False):
    """Build the search tool. Configuration decides how it searches (agent.py passes the settings);
    the model always sees the same tool name, description and argument."""

    @tool('search_policy', response_format='content_and_artifact')
    def search_policy(query: str) -> tuple[str, list[dict]]:
        """Search the support policy library. Returns the most relevant policy sections, each with
        an id in square brackets. Cite those ids in your answer."""
        raise_if_planned('search_policy')
        hits = get_index(include_superseded=not exclude_superseded, stemming=stemming).search(query, k=k)
        if not hits:
            return 'No policy section matches this query.', []
        content = '\n\n'.join(
            f'[{hit.chunk.id}] {hit.chunk.title} > {hit.chunk.section}{_status_note(hit.chunk, show_status)}\n'
            f'{hit.chunk.text}' for hit in hits)
        # The model reads `content`. The `artifact` is for the application: which sections were
        # retrieved, and how they ranked. Evidence, validation and run records use it; the model never
        # sees it.
        artifact = [{'id': hit.chunk.id, 'title': hit.chunk.title, 'score': round(hit.score, 3),
                     'rank': hit.rank} for hit in hits]
        return content, artifact

    return search_policy


def _status_note(chunk, show_status: bool) -> str:
    if not show_status:
        return ''
    if chunk.status == 'superseded':
        return ' (SUPERSEDED: no longer in force)'
    return f' (current, in force since {chunk.effective})'


# The default search tool: 3 sections, no status shown, every document indexed.
search_policy = make_search_policy()


@tool
def check_service_status(service: ServiceName) -> str:
    """Return the current demo status of one supported service."""
    raise_if_planned('check_service_status')
    return SERVICE_STATUS[service]


# --- Write-capable tools: change data, so a human must approve them -----------------


def note_key(ticket_id: str, note: str) -> str:
    """The idempotency key of a ticket note: the same note on the same ticket always gets the same key."""
    return f'{ticket_id}:{hashlib.sha256(note.encode()).hexdigest()[:12]}'


@tool
def update_ticket(ticket_id: str, note: str) -> str:
    """Append a note to a support ticket such as T-901. This changes data."""
    key = note_key(ticket_id, note)
    if key in APPLIED_WRITES:
        # A repeated call (a retry, or the model proposing the same note again) writes nothing.
        return f'Ticket {ticket_id} already has this note. Nothing was written twice.'
    fault = next_fault('update_ticket')  # a planned failure (app/faults.py), for tests and demos
    if fault == 'timeout':
        raise TimeoutError('the ticket service did not answer')  # nothing was written
    AUDIT_LOG.append({'action': 'update_ticket', 'ticket_id': ticket_id, 'note': note})
    APPLIED_WRITES.add(key)
    if fault == 'timeout_after_write':
        raise TimeoutError('the ticket service did not confirm the update')  # it WAS written
    return f'Ticket {ticket_id} updated.'


@tool
def issue_service_credit(customer_id: str, amount_usd: float, reason: str) -> str:
    """Issue a service credit to a customer. This changes data."""
    AUDIT_LOG.append({'action': 'issue_service_credit', 'customer_id': customer_id,
                      'amount_usd': amount_usd, 'reason': reason})
    return f'Credit of ${amount_usd:.2f} issued to {customer_id}.'


# The safety classification lives with the tools. agent.py turns it into policy:
# every tool in WRITE_TOOLS pauses for human approval and is never retried automatically.
READ_ONLY_TOOLS = [lookup_customer, search_policy, check_service_status]
WRITE_TOOLS = [update_ticket, issue_service_credit]


def reset_demo_state() -> None:
    """Forget every write. For tests, demos and evaluation runs."""
    AUDIT_LOG.clear()
    APPLIED_WRITES.clear()
