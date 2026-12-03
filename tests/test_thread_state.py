"""Where does a conversation stand? GET /threads/{thread_id}, from Module 7's Exercise 4.

Module 8 adds one rule: reading a thread's state is not a run. It makes no model call
and writes no run record, and it returns the response the last request returned.
"""

import pytest
from fastapi.testclient import TestClient

from app.agent import build_support_agent
from app.errors import ThreadNotFoundError
from app.main import create_app, get_support_service
from app.schemas import ChatRequest, CompletedResponse, DecisionRequest
from app.service import SupportService
from app.settings import Settings
from app.tools import AUDIT_LOG
from tests.scripted_model import ScriptedChatModel, final, search, write_then_answer


class FakeStateService:
    def state(self, thread_id):
        if thread_id == 'missing':
            raise ThreadNotFoundError(thread_id)
        return CompletedResponse(thread_id=thread_id, message='last answer', outcome='answered')


def test_state_route_returns_the_answer_or_404():
    app = create_app()
    app.dependency_overrides[get_support_service] = FakeStateService
    with TestClient(app) as client:
        found = client.get('/threads/t-1')
        assert found.status_code == 200 and found.json()['message'] == 'last answer'
        missing = client.get('/threads/missing')
        assert (missing.status_code, missing.json()['error']) == (404, 'thread_not_found')


def test_state_of_a_paused_thread_is_the_pending_action():
    AUDIT_LOG.clear()
    service = SupportService(build_support_agent(model=write_then_answer()))
    paused = service.chat(ChatRequest(message='Update ticket T-901'))
    assert service.state(paused.thread_id) == paused  # the same response, read again
    assert AUDIT_LOG == []  # reading never writes


def test_state_of_an_answered_thread_is_its_last_answer_and_records_nothing():
    records, turns = [], []
    model = ScriptedChatModel(messages=iter([search('annual plan refund'),
                                             final('Refunds after 14 days need a billing review.',
                                                   cited=['refunds#annual-plans'])]))
    settings = Settings(_env_file=None, model_name='offline:demo')
    service = SupportService(build_support_agent(settings, model=model), settings=settings,
                             run_sink=records.append, on_turn=turns.append)
    answered = service.chat(ChatRequest(message='Can I get a refund on my annual plan after 20 days?'))
    before = (model.calls, len(records), len(turns))
    state = service.state(answered.thread_id)
    assert state == answered.model_copy(update={'run_id': None})  # the same answer, and reading is not a run
    assert (model.calls, len(records), len(turns)) == before  # no model call, no run record, no turn


def test_state_after_a_decision_is_the_final_answer():
    AUDIT_LOG.clear()
    service = SupportService(build_support_agent(model=write_then_answer()))
    paused = service.chat(ChatRequest(message='Update ticket T-901'))
    decided = service.decide(paused.thread_id, DecisionRequest(decisions=[{'type': 'approve'}]))
    assert service.state(paused.thread_id) == decided
    assert len(AUDIT_LOG) == 1  # written once, by the decision; never by a read
    AUDIT_LOG.clear()


def test_state_of_an_unknown_thread_fails_before_any_model_call():
    model = ScriptedChatModel(messages=iter([]))
    service = SupportService(build_support_agent(model=model))
    with pytest.raises(ThreadNotFoundError):
        service.state('missing')
    assert model.calls == 0
