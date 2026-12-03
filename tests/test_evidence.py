"""Evidence: what the tools did in this turn, read from the conversation."""

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.evidence import TurnEvidence, collect_evidence


def test_evidence_comes_only_from_the_current_turn():
    messages = [
        HumanMessage('first question'),
        AIMessage('', tool_calls=[{'name': 'search_policy', 'args': {'query': 'x'}, 'id': 'a', 'type': 'tool_call'}]),
        ToolMessage('...', tool_call_id='a', name='search_policy', artifact=[{'id': 'old#section', 'title': 'Old'}]),
        HumanMessage('second question'),
        AIMessage('', tool_calls=[{'name': 'lookup_customer', 'args': {}, 'id': 'b', 'type': 'tool_call'},
                                  {'name': 'update_ticket', 'args': {}, 'id': 'c', 'type': 'tool_call'},
                                  {'name': 'check_service_status', 'args': {}, 'id': 'd', 'type': 'tool_call'}]),
        ToolMessage('{}', tool_call_id='b', name='lookup_customer'),
        ToolMessage('Ticket updated.', tool_call_id='c', name='update_ticket'),
        ToolMessage('not available', tool_call_id='d', name='check_service_status', status='error'),
    ]
    evidence = collect_evidence(messages)
    assert evidence == TurnEvidence(retrieved={}, facts=['lookup_customer'], writes=['update_ticket'],
                                    failures=['check_service_status'])
