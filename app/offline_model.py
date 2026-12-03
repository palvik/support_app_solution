"""A deterministic stand-in for a chat model: local rules, no network, no key, not AI.

Select it with MODEL_NAME=offline:demo. It lets the whole application run when no provider is
available. It reads the latest user message and follows fixed rules:

1. Gather evidence with read-only tools: customer IDs, service status, and a policy search
   with the user's own words (unless the request is a write).
2. Propose writes the user asked for: ticket updates first, then a service credit.
3. Finish the turn with a SupportAnswer built from what the tools returned.

Its answers say what its rules found, nothing more. It is useful for testing the application
and the evaluation harness; it says nothing about how good a real model's answers would be.
"""

import re

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

OFFLINE_MODEL_NAME = 'offline:demo'

PREFIX = '[offline demo model]'
HELP = (
    f'{PREFIX} I follow fixed rules, not AI. Ask about a support policy (refunds, renewals, '
    'service credits, cancellations...), mention a customer (C-1001, C-1002) or a service status '
    '(billing, authentication, api), or ask me to update a ticket such as T-901.'
)
ANSWER_TOOL = 'SupportAnswer'
SERVICE_WORDS = {'billing': 'billing', 'authentication': 'authentication', 'login': 'authentication', 'api': 'api'}
STATUS_WORDS = ('status', 'outage', 'degraded', 'down', 'incident', 'working', 'problems')
WRITE_NAMES = ('update_ticket', 'issue_service_credit')


class OfflineDemoModel(BaseChatModel):
    """Answers from fixed rules. The agent, tools, middleware and checkpointer stay real."""

    @property
    def _llm_type(self) -> str:
        return 'offline-demo'

    def bind_tools(self, tools, **kwargs):
        # create_agent calls this to tell a real model which tools it may call. These rules already
        # know the support tools and SupportAnswer, so there is nothing to bind.
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self._reply(messages))])

    def _reply(self, messages: list[BaseMessage]) -> AIMessage:
        start = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
        request = messages[start].text
        this_turn = messages[start + 1:]
        requested = [call for m in this_turn if isinstance(m, AIMessage) for call in m.tool_calls]

        def call(name, **args):
            return {'name': name, 'args': args, 'id': f'offline-{len(messages)}-{name}-{len(args)}', 'type': 'tool_call'}

        def not_requested(name, **args):
            return not any(c['name'] == name and c['args'] == args for c in requested)

        updates = _ticket_updates(request)
        credit = _credit_request(request)

        # 1. Evidence first: every read-only lookup the request calls for, in one step.
        lookups = [call(name, **args) for name, args in _read_only_requests(request, is_write=bool(updates or credit))
                   if not_requested(name, **args)]
        if lookups:
            return AIMessage(content='', tool_calls=_unique_ids(lookups))

        # 2. Writes the user explicitly asked for: all ticket updates together, then a credit.
        pending_updates = [call('update_ticket', **args) for args in updates if not_requested('update_ticket', **args)]
        if pending_updates:
            return AIMessage(content='', tool_calls=_unique_ids(pending_updates))
        if credit and not_requested('issue_service_credit', **credit):
            return AIMessage(content='', tool_calls=[call('issue_service_credit', **credit)])

        # 3. Finish: a structured answer from what the tools returned during this turn.
        return AIMessage(content='', tool_calls=[call(ANSWER_TOOL, **_answer(request, this_turn))])


def _without_quotes(text: str) -> str:
    """Ignore quoted note text when looking for keywords."""
    return re.sub(r"'[^']*'|\"[^\"]*\"", ' ', text)


def _read_only_requests(request: str, *, is_write: bool) -> list[tuple[str, dict]]:
    text = _without_quotes(request)
    lower = text.lower()
    found = [('lookup_customer', {'customer_id': cid}) for cid in dict.fromkeys(re.findall(r'\bC-\d{4}\b', text))]
    if any(word in lower for word in STATUS_WORDS):
        services = dict.fromkeys(SERVICE_WORDS[w] for w in SERVICE_WORDS if re.search(rf'\b{w}\b', lower))
        found += [('check_service_status', {'service': service}) for service in services]
    if not is_write and len(lower.split()) >= 3:
        found.append(('search_policy', {'query': text.strip()}))
    return found


def _ticket_updates(request: str) -> list[dict]:
    if not re.search(r'\b(update|add (a|the) note|note on)\b', request, re.IGNORECASE):
        return []
    tickets = dict.fromkeys(re.findall(r'\bT-\d{3,}\b', request))
    quoted = re.search(r"'([^']+)'|\"([^\"]+)\"", request)
    after_colon = re.search(r'\bnote:\s*([^.!?]+)', request, re.IGNORECASE)
    if quoted:
        note = quoted.group(1) or quoted.group(2)
    elif after_colon:
        note = after_colon.group(1).strip()
    else:
        note = 'Requested through the support API.'
    return [{'ticket_id': ticket, 'note': note} for ticket in tickets]


def _credit_request(request: str) -> dict | None:
    text = _without_quotes(request)
    if not re.search(r'\b(issue|give|grant|apply)\b.*\bcredit\b', text, re.IGNORECASE):
        return None
    customer = re.search(r'\bC-\d{4}\b', text)
    if not customer:
        return None
    amount = re.search(r'\$\s?(\d+(?:\.\d{1,2})?)', text)
    reason = re.search(r'\bfor (?:the )?([^.!?]+)', text, re.IGNORECASE)
    return {
        'customer_id': customer.group(0),
        'amount_usd': float(amount.group(1)) if amount else 10.0,
        'reason': reason.group(1).strip() if reason else 'Requested through the support API.',
    }


def _unique_ids(calls: list[dict]) -> list[dict]:
    for index, call in enumerate(calls):
        call['id'] = f'{call["id"]}-{index}'
    return calls


def _answer(request: str, this_turn: list[BaseMessage]) -> dict:
    """The SupportAnswer arguments: outcome, message and citations, from this turn's tool results."""
    calls = {c['id']: c for m in this_turn if isinstance(m, AIMessage) for c in m.tool_calls}
    results = [m for m in this_turn if isinstance(m, ToolMessage) and m.name != ANSWER_TOOL]
    lines, cited, failed = [], [], False
    for result in results:
        call = calls.get(result.tool_call_id, {'name': result.name, 'args': {}})
        if result.status == 'error':
            if call['name'] in WRITE_NAMES:
                args = ', '.join(f'{k}={v}' for k, v in call['args'].items())
                lines.append(f'Not executed (rejected by the reviewer): {call["name"]}({args}).')
            else:
                failed = True
                lines.append(f'{call["name"]} could not be checked right now.')
        elif result.name == 'search_policy':
            if result.artifact:  # cite the best-ranked section only
                top = result.artifact[0]
                section_text = result.text.split('\n\n')[0].split('\n', 1)[1]
                lines.append(f'{top["title"]} [{top["id"]}]: {section_text}')
                cited.append(top['id'])
        else:
            lines.append(f'{call["name"]}: {result.text}')
    if lines:
        outcome = 'cannot_answer' if failed and not cited else 'answered'
        return {'message': f'{PREFIX} ' + ' | '.join(lines), 'outcome': outcome, 'cited_sources': cited}
    short = len(request.split()) < 5
    return {'message': HELP, 'outcome': 'clarify' if short else 'cannot_answer', 'cited_sources': []}
