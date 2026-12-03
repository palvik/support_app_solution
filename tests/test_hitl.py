"""Module 7, §11 and its Exercise 3: prove the approval gate with the real agent and middleware.

make_service() runs the real graph with a scripted model that proposes one ticket
update. AUDIT_LOG shows whether the write actually happened.
"""

import pytest

from app.agent import build_support_agent
from app.errors import ApprovalPendingError
from app.schemas import ChatRequest, DecisionRequest
from app.service import SupportService
from app.tools import AUDIT_LOG
from tests.scripted_model import write_then_answer


@pytest.fixture(autouse=True)
def clean_audit():
    AUDIT_LOG.clear()
    yield
    AUDIT_LOG.clear()


def make_service():
    return SupportService(build_support_agent(model=write_then_answer()))


def test_write_request_pauses_with_its_arguments():
    service = make_service()
    paused = service.chat(ChatRequest(message='Update ticket T-901'))
    assert paused.status == 'approval_required'
    assert paused.pending_actions[0].arguments == {'ticket_id': 'T-901', 'note': 'Confirmed outage'}
    assert AUDIT_LOG == []  # paused before the write: nothing has changed yet


def test_pause_then_approve():
    service = make_service()
    paused = service.chat(ChatRequest(message='Update ticket T-901'))
    assert paused.status == 'approval_required'
    assert paused.pending_actions[0].arguments == {'ticket_id': 'T-901', 'note': 'Confirmed outage'}
    assert AUDIT_LOG == []
    done = service.decide(paused.thread_id, DecisionRequest(decisions=[{'type': 'approve'}]))
    assert done.status == 'completed' and done.thread_id == paused.thread_id
    assert AUDIT_LOG == [{'action': 'update_ticket', 'ticket_id': 'T-901', 'note': 'Confirmed outage'}]


def test_reject_never_writes():
    service = make_service()
    paused = service.chat(ChatRequest(message='Update ticket T-901'))
    done = service.decide(paused.thread_id, DecisionRequest(decisions=[{'type': 'reject'}]))
    assert done.status == 'completed'
    assert AUDIT_LOG == []


def test_pending_chat_is_refused_without_losing_the_action():
    service = make_service()
    paused = service.chat(ChatRequest(message='Update ticket T-901'))
    with pytest.raises(ApprovalPendingError):
        service.chat(ChatRequest(message='Why?', thread_id=paused.thread_id))
    assert AUDIT_LOG == []
    done = service.decide(paused.thread_id, DecisionRequest(decisions=[{'type': 'approve'}]))
    assert done.status == 'completed' and len(AUDIT_LOG) == 1
