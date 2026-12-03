"""Deterministic integration: HTTP adapter + actual service/graph/HITL middleware."""
import pytest
from app.settings import get_settings
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from app.agent import build_support_agent
import app.main as main_module
from app.main import create_app, get_support_service
from app.service import SupportService
from app.tools import AUDIT_LOG
from tests.scripted_model import ScriptedChatModel, final, ticket_call, write_then_answer


@pytest.mark.parametrize('kind', ['approve', 'reject'])
def test_http_pending_guard_and_decision_with_actual_service(kind):
    service = SupportService(build_support_agent(model=write_then_answer()))
    app = create_app()
    app.dependency_overrides[get_support_service] = lambda: service
    AUDIT_LOG.clear()
    try:
        with TestClient(app) as client:
            pending = client.post('/chat', json={'message': 'Update ticket T-901'}).json()
            tid = pending['thread_id']
            assert pending['pending_actions'][0]['arguments']['ticket_id'] == 'T-901'
            assert AUDIT_LOG == []
            blocked = client.post('/chat', json={'message': 'Why?', 'thread_id': tid})
            assert blocked.status_code == 409
            assert blocked.json()['error'] == 'approval_pending'
            completed = client.post(f'/threads/{tid}/decisions',
                json={'decisions': [{'type': kind}]})
            assert completed.status_code == 200
            assert completed.json()['status'] == 'completed'
            assert len(AUDIT_LOG) == (1 if kind == 'approve' else 0)
            repeated = client.post(f'/threads/{tid}/decisions',
                json={'decisions': [{'type': kind}]})
            assert repeated.status_code == 409
            assert repeated.json()['error'] == 'no_pending_approval'
    finally:
        app.dependency_overrides.clear()
        AUDIT_LOG.clear()


def test_wrong_decision_count_is_409_and_can_be_corrected():
    model = write_then_answer(ticket_call(), ticket_call('T-902', call_id='write-2'))
    service = SupportService(build_support_agent(model=model))
    app = create_app()
    app.dependency_overrides[get_support_service] = lambda: service
    AUDIT_LOG.clear()
    try:
        with TestClient(app) as client:
            pending = client.post('/chat', json={'message': 'Update two tickets'}).json()
            tid = pending['thread_id']
            bad = client.post(f'/threads/{tid}/decisions',
                json={'decisions': [{'type': 'approve'}]})
            assert bad.status_code == 409
            assert bad.json()['error'] == 'invalid_decisions'
            assert AUDIT_LOG == []
            good = client.post(f'/threads/{tid}/decisions',
                json={'decisions': [{'type': 'approve'}, {'type': 'reject'}]})
            assert good.status_code == 200
            assert [x['ticket_id'] for x in AUDIT_LOG] == ['T-901']
    finally:
        app.dependency_overrides.clear()
        AUDIT_LOG.clear()


def test_decision_can_return_another_pending_action():
    model = ScriptedChatModel(messages=iter([
        AIMessage(content='', tool_calls=[ticket_call()]),
        AIMessage(content='', tool_calls=[ticket_call('T-902', call_id='write-2')]),
        final('finished'),
    ]))
    service = SupportService(build_support_agent(model=model))
    from app.schemas import ChatRequest, DecisionRequest
    AUDIT_LOG.clear()
    try:
        first = service.chat(ChatRequest(message='Update two tickets sequentially'))
        second = service.decide(first.thread_id,
            DecisionRequest(decisions=[{'type': 'approve'}]))
        assert second.status == 'approval_required'
        assert second.thread_id == first.thread_id
        assert second.pending_actions[0].arguments['ticket_id'] == 'T-902'
        assert len(AUDIT_LOG) == 1
        completed = service.decide(second.thread_id,
            DecisionRequest(decisions=[{'type': 'reject'}]))
        assert completed.status == 'completed'
        assert len(AUDIT_LOG) == 1
    finally:
        AUDIT_LOG.clear()


def test_a_lost_response_is_read_again_with_get():
    """A client that missed a response asks where the thread stands."""
    service = SupportService(build_support_agent(model=write_then_answer()))
    app = create_app()
    app.dependency_overrides[get_support_service] = lambda: service
    AUDIT_LOG.clear()
    try:
        with TestClient(app) as client:
            assert client.get('/threads/never-issued').json()['error'] == 'thread_not_found'
            pending = client.post('/chat', json={'message': 'Update ticket T-901'}).json()
            assert client.get(f"/threads/{pending['thread_id']}").json() == pending
            decided = client.post(f"/threads/{pending['thread_id']}/decisions",
                                  json={'decisions': [{'type': 'approve'}]}).json()
            assert client.get(f"/threads/{pending['thread_id']}").json() == decided
            assert len(AUDIT_LOG) == 1  # reading the state never runs anything
    finally:
        app.dependency_overrides.clear()
        AUDIT_LOG.clear()

@pytest.fixture
def offline_app(monkeypatch):
    """The shipped application, unchanged, configured with MODEL_NAME=offline:demo."""
    monkeypatch.setenv('MODEL_NAME', 'offline:demo')
    get_settings.cache_clear()
    monkeypatch.setattr(main_module, 'support_service', SupportService())  # a fresh service, for this test
    AUDIT_LOG.clear()
    yield create_app()
    get_settings.cache_clear()
    AUDIT_LOG.clear()


def test_the_real_dependency_runs_end_to_end_offline(offline_app):
    with TestClient(offline_app) as client:
        start = client.post('/chat', json={'message': "Investigate customer C-1002's failed renewal."})
        assert start.status_code == 200 and start.json()['status'] == 'completed'
        tid = start.json()['thread_id']
        pending = client.post('/chat', json={'message': "Update ticket T-901 with the note 'Confirmed'.",
                                             'thread_id': tid}).json()
        assert pending['status'] == 'approval_required'
        assert pending['pending_actions'][0]['arguments'] == {'ticket_id': 'T-901', 'note': 'Confirmed'}
        done = client.post(f'/threads/{tid}/decisions', json={'decisions': [{'type': 'approve'}]}).json()
        assert done['status'] == 'completed' and len(AUDIT_LOG) == 1
        unknown = client.post('/chat', json={'message': 'hi', 'thread_id': 'never-issued'})
        assert unknown.status_code == 404
