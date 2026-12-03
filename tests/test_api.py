"""API-adapter tests: routes, validation, status codes and the error shape.

A fake service replaces the real one through FastAPI's dependency_overrides, so
these tests need no key, no network and no LangGraph run.
"""

import pytest
from fastapi.testclient import TestClient

from app.errors import ApprovalPendingError, NoPendingApprovalError, ProviderUnavailableError, ThreadNotFoundError
import app.main as main_module
from app.main import create_app, get_support_service
from app.service import SupportService
from app.schemas import ApprovalRequiredResponse, CompletedResponse, PendingAction


class FakeSupportService:
    """Fixed scenarios: special inputs trigger each path. Real workflow state is tested elsewhere."""

    def __init__(self):
        self.calls = []

    def chat(self, body):
        self.calls.append(body)
        if body.thread_id == 'missing':
            raise ThreadNotFoundError()
        if body.thread_id == 'pending':
            raise ApprovalPendingError()
        if body.message == 'provider down':
            raise ProviderUnavailableError('private SDK details')
        if body.message == 'crash':
            raise RuntimeError('private implementation details')
        if body.message == 'write':
            return ApprovalRequiredResponse(thread_id=body.thread_id or 'new-thread', pending_actions=[
                PendingAction(tool_name='update_ticket', arguments={'ticket_id': 'T-901', 'note': 'demo'},
                              allowed_decisions=['approve', 'reject'])])
        return CompletedResponse(thread_id=body.thread_id or 'new-thread', message='fake answer', outcome='answered')

    def decide(self, thread_id, body):
        if thread_id == 'missing':
            raise ThreadNotFoundError()
        if thread_id == 'complete':
            raise NoPendingApprovalError()
        return CompletedResponse(thread_id=thread_id, message='decision received', outcome='answered')


@pytest.fixture
def client_and_fake():
    fake = FakeSupportService()
    app = create_app()  # a fresh app per test keeps overrides isolated
    app.dependency_overrides[get_support_service] = lambda: fake
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client, fake


def test_health_needs_no_service():
    with TestClient(create_app()) as client:
        assert client.get('/health').json() == {'status': 'ok'}


def test_new_chat_and_continuation(client_and_fake):
    client, fake = client_and_fake
    first = client.post('/chat', json={'message': 'hello'}).json()
    assert first == {'status': 'completed', 'thread_id': 'new-thread', 'message': 'fake answer',
                     'outcome': 'answered', 'sources': [], 'run_id': None}
    continued = client.post('/chat', json={'message': 'next', 'thread_id': first['thread_id']}).json()
    assert continued['thread_id'] == first['thread_id']
    assert len(fake.calls) == 2


@pytest.mark.parametrize('body', [{}, {'message': ''}, {'message': '   '}, {'message': 'hi', 'threadId': 'typo'}])
def test_invalid_input_never_reaches_the_service(client_and_fake, body):
    client, fake = client_and_fake
    response = client.post('/chat', json=body)
    assert response.status_code == 422
    assert response.json()['error'] == 'invalid_request'
    assert response.json()['details']
    assert fake.calls == []


@pytest.mark.parametrize('body, status, error', [
    ({'message': 'hi', 'thread_id': 'missing'}, 404, 'thread_not_found'),
    ({'message': 'hi', 'thread_id': 'pending'}, 409, 'approval_pending'),
    ({'message': 'provider down'}, 503, 'provider_unavailable'),
    ({'message': 'crash'}, 500, 'internal_error'),
])
def test_application_errors_have_one_public_shape(client_and_fake, body, status, error):
    client, _ = client_and_fake
    response = client.post('/chat', json=body)
    assert response.status_code == status
    assert response.json()['error'] == error
    assert 'private' not in response.text  # internal details never reach the client


def test_invalid_body_never_builds_the_agent(monkeypatch):
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    fresh = SupportService()  # the real service, with no agent built yet
    monkeypatch.setattr(main_module, 'support_service', fresh)
    with TestClient(create_app()) as client:
        assert client.post('/chat', json={'message': ''}).status_code == 422
    assert fresh._agent is None  # no provider client was constructed


def test_pending_response_has_arguments(client_and_fake):
    client, _ = client_and_fake
    response = client.post('/chat', json={'message': 'write'})
    assert response.status_code == 200
    body = response.json()
    assert body['status'] == 'approval_required'
    assert body['pending_actions'][0]['arguments'] == {'ticket_id': 'T-901', 'note': 'demo'}


def test_decisions_and_protocol_errors(client_and_fake):
    client, _ = client_and_fake
    approve = {'decisions': [{'type': 'approve'}]}
    done = client.post('/threads/example/decisions', json=approve)
    assert done.status_code == 200
    assert done.json()['status'] == 'completed' and done.json()['thread_id'] == 'example'
    for thread, status, error in [('missing', 404, 'thread_not_found'), ('complete', 409, 'no_pending_approval')]:
        response = client.post(f'/threads/{thread}/decisions', json=approve)
        assert (response.status_code, response.json()['error']) == (status, error)
    empty = client.post('/threads/example/decisions', json={'decisions': []})
    assert (empty.status_code, empty.json()['error']) == (422, 'invalid_request')
