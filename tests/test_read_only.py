"""Service tests: the real agent, middleware and checkpointer, with a scripted model."""

import pytest

from app.agent import build_support_agent
from app.errors import ThreadNotFoundError
from app.schemas import ChatRequest
from app.service import SupportService
from tests.scripted_model import ScriptedChatModel, final


def make_service(*replies):
    """A real service whose model answers with these replies, in order, and nothing else."""
    return SupportService(build_support_agent(model=ScriptedChatModel(messages=iter(replies))))


def test_read_only_service():
    response = make_service(final('hello', outcome='clarify')).chat(ChatRequest(message='hello'))
    assert response.status == 'completed'
    assert response.message == 'hello'
    assert response.outcome == 'clarify'
    assert response.thread_id


def test_unknown_thread_is_checked_before_invoking():
    service = make_service()  # an empty script: any model call would fail the test
    with pytest.raises(ThreadNotFoundError):
        service.chat(ChatRequest(message='hello', thread_id='missing'))


def test_continuation_uses_the_same_checkpoint():
    service = make_service(final('one', outcome='clarify'), final('two', outcome='clarify'))
    first = service.chat(ChatRequest(message='first'))
    second = service.chat(ChatRequest(message='next', thread_id=first.thread_id))
    assert second.thread_id == first.thread_id
    state = service.agent.get_state({'configurable': {'thread_id': first.thread_id}})
    assert [m.content for m in state.values['messages'] if m.type == 'human'] == ['first', 'next']
