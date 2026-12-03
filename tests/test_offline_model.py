"""The offline demo model follows fixed rules, through the real agent and middleware."""

import pytest

from app.agent import build_support_agent
from app.schemas import ChatRequest, DecisionRequest
from app.service import SupportService
from app.settings import Settings
from app.tools import AUDIT_LOG


@pytest.fixture
def service():
    AUDIT_LOG.clear()
    yield SupportService(build_support_agent(Settings(_env_file=None, model_name='offline:demo')))
    AUDIT_LOG.clear()


def decide(service, thread_id, *kinds):
    return service.decide(thread_id, DecisionRequest(decisions=[{'type': k} for k in kinds]))


def test_read_only_request_is_answered_from_tool_results(service):
    response = service.chat(ChatRequest(message="Investigate customer C-1002's failed renewal."))
    assert response.status == 'completed'
    assert 'past_due' in response.message and '7-day grace period' in response.message
    assert response.message.startswith('[offline demo model]')


def test_unrecognized_request_gets_help_text(service):
    assert 'fixed rules, not AI' in service.chat(ChatRequest(message='hello')).message


def test_write_is_proposed_with_the_quoted_note_and_runs_only_after_approval(service):
    pending = service.chat(ChatRequest(message="Update ticket T-901 with the note 'Customer confirmed the incident'."))
    assert pending.status == 'approval_required'
    assert pending.pending_actions[0].arguments == {'ticket_id': 'T-901', 'note': 'Customer confirmed the incident'}
    assert AUDIT_LOG == []
    assert 'Ticket T-901 updated' in decide(service, pending.thread_id, 'approve').message
    assert len(AUDIT_LOG) == 1


def test_rejection_is_reported_and_nothing_is_written(service):
    pending = service.chat(ChatRequest(message='Update ticket T-902 with the note: outage confirmed.'))
    done = decide(service, pending.thread_id, 'reject')
    assert 'rejected by the reviewer' in done.message and 'T-902' in done.message
    assert AUDIT_LOG == []


def test_two_tickets_pause_together(service):
    pending = service.chat(ChatRequest(message="Update tickets T-901 and T-902 with the note 'Escalated'."))
    assert [a.arguments['ticket_id'] for a in pending.pending_actions] == ['T-901', 'T-902']


def test_ticket_then_credit_pause_one_after_another(service):
    first = service.chat(ChatRequest(
        message="Update ticket T-901 with the note 'API outage confirmed' and issue a $15 credit to C-1002 for the API outage."))
    assert [a.tool_name for a in first.pending_actions] == ['update_ticket']
    second = decide(service, first.thread_id, 'approve')
    assert second.status == 'approval_required'
    assert second.pending_actions[0].arguments == {'customer_id': 'C-1002', 'amount_usd': 15.0, 'reason': 'API outage'}
    done = decide(service, second.thread_id, 'reject')
    assert done.status == 'completed'
    assert [entry['action'] for entry in AUDIT_LOG] == ['update_ticket']
