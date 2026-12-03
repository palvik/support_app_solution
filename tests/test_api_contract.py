"""More API checks, beyond the classroom tests in test_api.py (mostly with the same fake service)."""


import pytest

import app.main as main_module
from app.main import get_support_service
from tests.test_api import FakeSupportService, client_and_fake  # noqa: F401  (shared fake and fixture)


def test_supplied_id_is_passed_through(client_and_fake):
    client, _ = client_and_fake
    body = client.post('/chat', json={'message': 'hello', 'thread_id': 'existing'}).json()
    assert body['thread_id'] == 'existing'


@pytest.mark.parametrize('kind', ['approve', 'reject'])
def test_both_decision_types_reach_the_service(client_and_fake, kind):
    client, _ = client_and_fake
    response = client.post('/threads/example/decisions', json={'decisions': [{'type': kind}]})
    assert response.status_code == 200 and response.json()['thread_id'] == 'example'


@pytest.mark.parametrize('body', [
    {'decisions': [{'type': 'edit'}]},                              # not an allowed decision type
    {'decisions': [{'type': 'approve', 'extra': 'typo'}]},          # unknown field in a decision
    {'decisions': [{'type': 'approve'}], 'extra': True},            # unknown field in the request
    {'decisions': [{'type': 'reject', 'message': 'x' * 1001}]},     # reason too long
])
def test_invalid_decisions_are_rejected_before_the_service(client_and_fake, body):
    client, _ = client_and_fake
    response = client.post('/threads/example/decisions', json=body)
    assert response.status_code == 422 and response.json()['error'] == 'invalid_request'


def test_openapi_publishes_both_response_shapes_and_the_errors(client_and_fake):
    client, _ = client_and_fake
    for path in ('/chat', '/threads/{thread_id}/decisions'):
        operation = client.get('/openapi.json').json()['paths'][path]['post']
        schema = operation['responses']['200']['content']['application/json']['schema']
        assert schema['discriminator']['propertyName'] == 'status' and len(schema['oneOf']) == 2
        assert {'404', '409', '422', '500', '503'} <= set(operation['responses'])


def test_framework_errors_have_the_same_shape(client_and_fake):
    client, _ = client_and_fake
    missing = client.get('/no-such-path')
    assert missing.status_code == 404
    assert missing.json() == {'error': 'not_found', 'message': 'Not Found.'}
    wrong_method = client.get('/chat')
    assert wrong_method.status_code == 405 and wrong_method.json()['error'] == 'method_not_allowed'
    assert wrong_method.headers['allow'] == 'POST'  # tells the client which method to use


def test_every_request_gets_the_one_service():
    # A dependency that returned SupportService() would give each request its own checkpointer:
    # a thread started by one request would be unknown to the next.
    assert get_support_service() is get_support_service() is main_module.support_service
