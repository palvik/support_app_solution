"""More service checks with the real agent and middleware, beyond test_hitl.py."""

import pytest

from app.agent import build_support_agent
from app.errors import InvalidDecisionsError, NoPendingApprovalError, ThreadNotFoundError
from app.schemas import ChatRequest, DecisionRequest
from app.service import SupportService
from app.tools import AUDIT_LOG
from tests.scripted_model import ScriptedChatModel, final, ticket_call, write_then_answer


@pytest.fixture(autouse=True)
def clean_audit():
    AUDIT_LOG.clear()
    yield
    AUDIT_LOG.clear()


def service_with(model):
    return SupportService(build_support_agent(model=model))


def decision(*kinds):
    return DecisionRequest(decisions=[{'type': kind} for kind in kinds])


def test_a_repeated_decision_cannot_write_twice():
    service = service_with(write_then_answer())
    pending = service.chat(ChatRequest(message='Update ticket T-901'))
    service.decide(pending.thread_id, decision('approve'))
    with pytest.raises(NoPendingApprovalError):
        service.decide(pending.thread_id, decision('approve'))
    assert len(AUDIT_LOG) == 1


def test_wrong_decision_count_does_not_consume_pending_actions():
    service = service_with(write_then_answer(ticket_call(), ticket_call('T-902', call_id='write-2')))
    pending = service.chat(ChatRequest(message='Update two tickets'))
    assert len(pending.pending_actions) == 2
    with pytest.raises(InvalidDecisionsError):
        service.decide(pending.thread_id, decision('approve'))
    assert AUDIT_LOG == []
    service.decide(pending.thread_id, decision('approve', 'reject'))
    assert [entry['ticket_id'] for entry in AUDIT_LOG] == ['T-901']


def test_unknown_ids_and_decisions_on_finished_threads():
    service = service_with(ScriptedChatModel(messages=iter([final('hello', outcome='clarify')])))
    with pytest.raises(ThreadNotFoundError):
        service.chat(ChatRequest(message='hello', thread_id='unknown'))
    with pytest.raises(ThreadNotFoundError):
        service.decide('unknown', decision('approve'))
    finished = service.chat(ChatRequest(message='hello'))
    with pytest.raises(NoPendingApprovalError):
        service.decide(finished.thread_id, decision('reject'))


def test_threads_continue_and_stay_isolated_in_real_checkpoints():
    model = ScriptedChatModel(messages=iter([final(t, outcome='clarify') for t in ('one', 'two', 'three')]))
    service = service_with(model)
    a = service.chat(ChatRequest(message='First user: remember alpha'))
    service.chat(ChatRequest(message='Continue alpha', thread_id=a.thread_id))
    b = service.chat(ChatRequest(message='Second user: remember beta'))

    def human_messages(thread_id):
        state = service.agent.get_state(service._config(thread_id))
        return [m.content for m in state.values['messages'] if m.type == 'human']

    assert human_messages(a.thread_id) == ['First user: remember alpha', 'Continue alpha']
    assert human_messages(b.thread_id) == ['Second user: remember beta']


def test_a_new_service_over_the_same_agent_sees_existing_state():
    original = service_with(write_then_answer())
    pending = original.chat(ChatRequest(message='Update ticket'))
    replacement = SupportService(original.agent)  # no second copy of state to drift
    assert replacement.decide(pending.thread_id, decision('approve')).status == 'completed'
    assert len(AUDIT_LOG) == 1


def test_the_agent_is_built_once_even_under_concurrent_first_use(monkeypatch):
    import threading
    import time

    import app.service as service_module

    built = []
    def slow_build():
        time.sleep(0.05)  # widen the window in which two threads could both start building
        built.append(1)
        return object()

    monkeypatch.setattr(service_module, 'build_support_agent', slow_build)
    service = SupportService()
    threads = [threading.Thread(target=lambda: service.agent) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(built) == 1
