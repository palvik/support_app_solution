"""Module 8 reliability policy, proved through the real agent, middleware and service.

The model is scripted, so each test controls exactly what the "model" does; tool failures are
injected with app.faults. Nothing here measures how good a real model is: that is evaluation.
"""

import pytest

import app.tools as tools_module
from app import faults
from app.agent import build_support_agent
from app.schemas import ChatRequest, DecisionRequest
from app.service import FALLBACK_INCOMPLETE, FALLBACK_UNVERIFIED, SupportService
from app.settings import Settings
from app.tools import AUDIT_LOG
from tests.scripted_model import ScriptedChatModel, calls, final, search, ticket_call, tool_call


class ManualClock:
    """A clock the test moves by hand, or that moves itself by `step` on every reading."""

    def __init__(self, step=0.0):
        self.now, self.step = 0.0, step

    def __call__(self):
        self.now += self.step
        return self.now


def make(*replies, clock=None, **settings):
    settings = Settings(_env_file=None, model_name='offline:demo', tool_retry_delay_seconds=0, **settings)
    clock = clock or ManualClock()
    model = ScriptedChatModel(messages=iter(replies))
    reports = []
    service = SupportService(build_support_agent(settings, model=model, clock=clock),
                             settings=settings, clock=clock, on_turn=reports.append)
    return service, model, reports


def ask(service, message='What is the refund policy for annual plans?'):
    return service.chat(ChatRequest(message=message))


@pytest.fixture
def count_attempts(monkeypatch):
    """Count every attempt of every read-only tool, including retried ones."""
    attempts = []
    original = tools_module.raise_if_planned

    def counting(tool_name):
        attempts.append(tool_name)
        original(tool_name)

    monkeypatch.setattr(tools_module, 'raise_if_planned', counting)
    return attempts


# --- Validation and fallback ---------------------------------------------------------------


def test_a_valid_cited_answer_reaches_the_client_with_its_sources():
    service, _, reports = make(search('annual plan refund'),
                               final('Annual refunds need a billing review.', cited=['refunds#annual-plans']))
    response = ask(service)
    assert (response.outcome, response.message) == ('answered', 'Annual refunds need a billing review.')
    assert [(s.id, s.title) for s in response.sources] == [('refunds#annual-plans', 'Refunds')]
    assert reports[-1].problems == []


def test_an_answer_citing_an_unretrieved_source_is_replaced():
    service, _, reports = make(search('annual plan refund'),
                               final('Refunds are always granted.', cited=['refunds#lifetime-plans']))
    response = ask(service)
    assert (response.outcome, response.message, response.sources) == ('needs_human', FALLBACK_UNVERIFIED, [])
    assert reports[-1].answer.message == 'Refunds are always granted.'  # kept for diagnosis, never shown
    assert 'not retrieved' in reports[-1].problems[0]


def test_a_plain_text_reply_is_not_trusted():
    from langchain_core.messages import AIMessage
    service, _, reports = make(AIMessage(content='Sure, refunds are fine!'))
    response = ask(service)
    assert (response.outcome, response.message) == ('needs_human', FALLBACK_UNVERIFIED)
    assert reports[-1].stop_reason == 'no_structured_answer'


def test_a_malformed_answer_is_sent_back_and_repaired():
    service, model, _ = make(final('', outcome='maybe'),  # schema-invalid: empty message, unknown outcome
                             final('Which plan do you mean?', outcome='clarify'))
    response = ask(service)
    assert (response.outcome, response.message) == ('clarify', 'Which plan do you mean?')
    assert model.calls == 2  # the repair costs one more model call


# --- Bounding the request ------------------------------------------------------------------


def test_the_model_call_budget_stops_an_endless_repair_loop():
    service, model, reports = make(*[final('', outcome='maybe') for _ in range(20)], max_model_calls=3)
    response = ask(service)
    assert model.calls == 3
    assert (response.outcome, response.message) == ('needs_human', FALLBACK_INCOMPLETE)
    assert reports[-1].stop_reason == 'call_limit'


def test_the_deadline_stops_the_run_before_the_next_model_call():
    clock = ManualClock(step=10)  # every reading of the clock is 10 seconds later
    service, model, reports = make(*[search(f'query {i}') for i in range(10)], final(),
                                   clock=clock, request_deadline_seconds=25)
    response = ask(service)
    # deadline at 10 + 25 = 35; the model runs at 20 and 30, and is not called at 40.
    assert model.calls == 2
    assert (response.outcome, reports[-1].stop_reason) == ('needs_human', 'deadline')


def test_a_resumed_run_gets_a_fresh_deadline():
    clock = ManualClock()
    service, _, _ = make(calls(ticket_call()), final('Ticket updated as requested.'),
                         clock=clock, request_deadline_seconds=60)
    pending = ask(service, 'Update ticket T-901')
    assert pending.status == 'approval_required'
    clock.now = 3600  # the reviewer decides an hour later
    done = service.decide(pending.thread_id, DecisionRequest(decisions=[{'type': 'approve'}]))
    assert (done.status, done.outcome) == ('completed', 'answered')
    assert len(AUDIT_LOG) == 1


# --- Tool failures ---------------------------------------------------------------------------


def status_then_answer(outcome='answered', message='Billing is operational.'):
    return (calls(tool_call('check_service_status', service='billing')), final(message, outcome=outcome, cited=()))


def test_a_transient_read_failure_is_retried_once_and_the_model_never_notices(count_attempts):
    service, _, reports = make(*status_then_answer())
    with faults.inject('check_service_status', 'timeout', times=1):
        response = ask(service, 'Is billing working?')
    assert count_attempts == ['check_service_status', 'check_service_status']
    assert response.outcome == 'answered'
    assert reports[-1].evidence.facts == ['check_service_status']


def test_a_read_that_keeps_timing_out_is_tried_twice_then_reported(count_attempts):
    service, _, reports = make(*status_then_answer('cannot_answer', 'I could not check the billing status.'))
    with faults.inject('check_service_status', 'timeout', times=1000):
        response = ask(service, 'Is billing working?')
    assert count_attempts == ['check_service_status'] * 2  # one attempt + one retry, then stop
    assert reports[-1].evidence.failures == ['check_service_status']
    assert response.outcome == 'cannot_answer'
    # After the last retry, the model is told the fixed message from describe_tool_failure().
    messages = service.agent.get_state({'configurable': {'thread_id': response.thread_id}}).values['messages']
    told = next(m.text for m in messages if getattr(m, 'name', None) == 'check_service_status')
    assert told.startswith('check_service_status is not available right now.')


def test_a_permanent_failure_is_not_retried(count_attempts):
    service, _, _ = make(*status_then_answer('cannot_answer', 'I could not check the billing status.'))
    with faults.inject('check_service_status', 'unavailable', times=1000):
        ask(service, 'Is billing working?')
    assert count_attempts == ['check_service_status']


def test_a_guess_after_a_failed_read_is_caught():
    # The status tool failed, yet the model answers as if it had checked: no evidence, so no answer.
    service, _, _ = make(*status_then_answer('answered', 'Billing is fully operational.'))
    with faults.inject('check_service_status', 'unavailable'):
        response = ask(service, 'Is billing working?')
    assert (response.outcome, response.message) == ('needs_human', FALLBACK_UNVERIFIED)


def test_a_bug_in_a_tool_is_not_disguised_as_an_outage(monkeypatch):
    attempts = []

    def broken(tool_name):
        attempts.append(tool_name)
        raise ValueError('a bug in our code')

    monkeypatch.setattr(tools_module, 'raise_if_planned', broken)
    service, _, _ = make(*status_then_answer())
    with pytest.raises(ValueError):
        ask(service, 'Is billing working?')
    assert attempts == ['check_service_status']  # a bug is not retried: it surfaces at once


# --- Writes: uncertain results and idempotency --------------------------------------------


def approve(service, thread_id):
    return service.decide(thread_id, DecisionRequest(decisions=[{'type': 'approve'}]))


def test_a_write_that_times_out_after_landing_is_not_retried(monkeypatch):
    attempts = []
    original = tools_module.next_fault
    monkeypatch.setattr(tools_module, 'next_fault', lambda name: attempts.append(name) or original(name))
    service, _, reports = make(calls(ticket_call()), final('The result is unknown; a person will check the ticket.',
                                                           outcome='needs_human', cited=()))
    pending = ask(service, 'Update ticket T-901')
    with faults.inject('update_ticket', 'timeout_after_write'):
        done = approve(service, pending.thread_id)
    assert attempts == ['update_ticket']  # tried once: idempotency would hide a retry, so count it
    assert len(AUDIT_LOG) == 1
    assert reports[-1].evidence.failures == ['update_ticket']
    assert done.outcome == 'needs_human'


def test_the_same_note_is_written_once_even_when_proposed_again():
    note = ticket_call(note='Customer confirmed')
    again = ticket_call(note='Customer confirmed', call_id='write-again')
    service, _, _ = make(calls(note), final('Done.'), calls(again), final('Done again.'))
    first = ask(service, 'Update ticket T-901')
    approve(service, first.thread_id)
    second = service.chat(ChatRequest(message='Please add that note again', thread_id=first.thread_id))
    approve(service, second.thread_id)
    assert AUDIT_LOG == [{'action': 'update_ticket', 'ticket_id': 'T-901', 'note': 'Customer confirmed'}]


def test_every_turn_is_reported_once():
    service, _, reports = make(calls(ticket_call()), final('Updated.'))
    pending = ask(service, 'Update ticket T-901')
    approve(service, pending.thread_id)
    assert [r.response.status for r in reports] == ['approval_required', 'completed']
