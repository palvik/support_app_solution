"""Application service: the boundary between application concepts and LangGraph.

Callers (an HTTP route, a CLI, a test) speak in application terms: a ChatRequest
goes in; a CompletedResponse or ApprovalRequiredResponse comes out. Everything
LangGraph-specific stays in this class: the config dict, checkpoint state,
interrupts and Command(resume=...).

Module 8: the service never passes the model's answer straight to a client. It validates the
structured answer against what happened in the turn, and answers with a safe fallback
(outcome needs_human) when the answer is missing or breaks a rule.
"""

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from threading import Lock
from uuid import uuid4

from langgraph.types import Command

from .agent import APP_VERSION, build_support_agent, provider_error
from .errors import (
    ApprovalPendingError,
    InvalidDecisionsError,
    NoPendingApprovalError,
    ThreadNotFoundError,
)
from .evidence import TurnEvidence, collect_evidence
from .limits import DEADLINE_MESSAGE, RequestContext
from .recording import JsonlRunSink, RunRecord, RunSink
from .schemas import (
    AgentResponse,
    ApprovalRequiredResponse,
    ChatRequest,
    CompletedResponse,
    DecisionRequest,
    PendingAction,
    SourceRef,
    SupportAnswer,
)
from .settings import Settings, get_settings
from .validation import check_answer, final_ai_text

_FROM_SETTINGS = object()  # run_sink default: record if settings.record_runs is on

# What the client sees instead of an answer the service could not trust.
FALLBACK_UNVERIFIED = ("I couldn't produce an answer I can verify from our records. "
                       'A support specialist will follow up in this conversation.')
FALLBACK_INCOMPLETE = ('This request could not be completed within its limits. '
                       'A support specialist will follow up in this conversation.')


@dataclass
class TurnReport:
    """Everything the service learned about one turn. Clients never see it; the run recorder
    and tests do."""

    thread_id: str
    response: AgentResponse
    answer: SupportAnswer | None = None  # the model's structured answer, if it produced one
    evidence: TurnEvidence | None = None
    problems: list[str] = field(default_factory=list)  # why the answer was replaced, if it was
    stop_reason: str | None = None  # 'call_limit', 'deadline' or 'no_structured_answer'


class SupportService:
    """The support application's use cases: chat, decide on proposed writes, and read a thread's state.

    The checkpointer is the single source of truth for each thread's state. Requests
    on one thread are assumed to arrive one at a time (classroom scope).
    """

    def __init__(self, agent=None, *, settings: Settings | None = None,
                 clock: Callable[[], float] = time.monotonic,
                 on_turn: Callable[[TurnReport], None] | None = None,
                 run_sink: RunSink | None = _FROM_SETTINGS):
        # Tests and demos pass an agent. The server passes nothing, so the real agent
        # (and its provider client) is built on first use, not at startup.
        self._agent = agent
        self._build_lock = Lock()
        self._settings = settings
        self._clock = clock  # the same clock as the agent's deadline middleware
        self._on_turn = on_turn  # called once per turn with its TurnReport
        self._run_sink = run_sink  # receives each finished run record; None: no records

    @property
    def agent(self):
        # "Only once" here means one agent per service. It is built on first use, and FastAPI runs
        # `def` routes in worker threads, so two first requests can arrive together: the lock lets
        # only one of them build it. (One service per server process is main.py's job.)
        with self._build_lock:
            if self._agent is None:
                self._agent = build_support_agent()
        return self._agent

    # --- Public use cases -----------------------------------------------------------

    def chat(self, body: ChatRequest) -> AgentResponse:
        """Start a conversation (no thread_id) or continue one the server issued."""
        if body.thread_id is None:
            thread_id = str(uuid4())  # the server owns thread identity
        else:
            thread_id = body.thread_id
            if self._require_thread(thread_id).interrupts:
                raise ApprovalPendingError(thread_id)
        return self._turn({'messages': [{'role': 'user', 'content': body.message}]}, thread_id, 'chat')

    def decide(self, thread_id: str, body: DecisionRequest) -> AgentResponse:
        """Resume a paused thread with one human decision per pending action."""
        snapshot = self._require_thread(thread_id)
        decisions = self._checked_decisions(snapshot, body)
        return self._turn(Command(resume={'decisions': decisions}), thread_id, 'decision',
                          input_text=json.dumps(decisions))

    def state(self, thread_id: str) -> AgentResponse:
        """Where the thread stands: its pending actions, or its last answer. Read only.

        The response is rebuilt from the checkpoint, so it is the one the last request returned
        (without its run_id: reading is not a run). No model call, no run record, no write.
        """
        snapshot = self._require_thread(thread_id)  # an unknown ID fails here, before any model call
        if snapshot.interrupts:
            return self._approval_response(snapshot.interrupts, thread_id)
        return self._finish(snapshot.values, thread_id).response

    # --- LangGraph details stay below this line ----------------------------------------

    @staticmethod
    def _config(thread_id: str) -> dict:
        return {'configurable': {'thread_id': thread_id}}

    def _require_thread(self, thread_id: str):
        """Return the thread's checkpoint snapshot, or fail if it never existed here."""
        snapshot = self.agent.get_state(self._config(thread_id))
        if snapshot.created_at is None:  # no checkpoint was ever written for this ID
            raise ThreadNotFoundError(thread_id)
        return snapshot

    def _checked_decisions(self, snapshot, body: DecisionRequest) -> list[dict]:
        """Validate decisions against what is actually pending, before resuming anything."""
        if not snapshot.interrupts:
            raise NoPendingApprovalError()
        pending = self._pending_request(snapshot.interrupts)
        if len(body.decisions) != len(pending['action_requests']):
            raise InvalidDecisionsError('Send one decision per pending action.')
        for decision, review in zip(body.decisions, pending['review_configs'], strict=True):
            if decision.type not in review['allowed_decisions']:
                raise InvalidDecisionsError(f'{decision.type!r} is not allowed for this action.')
        return [decision.model_dump(exclude_none=True) for decision in body.decisions]

    @staticmethod
    def _pending_request(interrupts) -> dict:
        """This agent pauses with one HITL interrupt holding one or more actions."""
        if len(interrupts) != 1:
            raise RuntimeError('Expected exactly one human-in-the-loop interrupt.')
        return interrupts[0].value

    def _sink(self, settings: Settings) -> RunSink | None:
        if self._run_sink is _FROM_SETTINGS:
            self._run_sink = JsonlRunSink(settings.runs_dir) if settings.record_runs else None
        return self._run_sink

    def _turn(self, payload, thread_id: str, kind: str, input_text: str | None = None) -> AgentResponse:
        """Run one request, and record it: also, and especially, when it fails."""
        settings = self._settings or get_settings()
        sink = self._sink(settings)
        run = None
        if sink is not None:
            run = RunRecord(
                run_id=str(uuid4()), thread_id=thread_id, kind=kind, model_requested=settings.model_name,
                app={'version': APP_VERSION, 'prompt_version': settings.prompt_version, 'retriever': 'bm25',
                     'search_k': settings.search_k, 'search_show_status': settings.search_show_status,
                     'search_exclude_superseded': settings.search_exclude_superseded,
                     'search_stemming': settings.search_stemming, 'max_model_calls': settings.max_model_calls,
                     'request_deadline_seconds': settings.request_deadline_seconds,
                     'reasoning_effort': settings.reasoning_effort})
        try:
            result = self._invoke(payload, thread_id, run, settings)
            if kind == 'chat':  # the stored message, after the PII middleware redacted it
                human = [m for m in result.value['messages'] if m.type == 'human']
                input_text = human[-1].text if human else None
            response = self._to_response(result, thread_id, run, input_text)
        except Exception as exc:
            if run is not None:
                sink(run.complete(input_message=input_text or self._redacted_input(thread_id),
                                  error=f'{type(exc).__name__}: {exc}'[:300]))
            raise
        return response

    def _redacted_input(self, thread_id: str) -> str | None:
        """The user's message as the agent stored it: after the PII middleware redacted it."""
        try:
            messages = self.agent.get_state(self._config(thread_id)).values.get('messages', [])
        except Exception:
            return None
        human = [m for m in messages if m.type == 'human']
        return human[-1].text if human else None

    def _invoke(self, payload, thread_id: str, run: RunRecord | None = None, settings: Settings | None = None):
        """Run the agent on this thread. Provider failures become application errors."""
        settings = settings or self._settings or get_settings()
        # A fresh deadline for every request, including one that resumes a paused run.
        context = RequestContext(deadline_at=self._clock() + settings.request_deadline_seconds, run=run)
        try:
            # version='v2' returns .value (the final state) and .interrupts (empty unless paused).
            return self.agent.invoke(payload, config=self._config(thread_id), context=context,
                                     version='v2')
        except Exception as exc:
            error = provider_error(exc)
            if error is None:
                raise  # a bug, not an outage: let it surface as a 500
            raise error from exc

    def _to_response(self, result, thread_id: str, run: RunRecord | None = None,
                     input_text: str | None = None) -> AgentResponse:
        """Translate the run's result into the public response the caller receives, and record the run."""
        if result.interrupts:
            report = TurnReport(thread_id, self._approval_response(result.interrupts, thread_id))
        else:
            report = self._finish(result.value, thread_id)
        if run is not None:
            report.response.run_id = run.run_id
            self._sink(self._settings or get_settings())(run.complete(input_message=input_text, report=report))
        if self._on_turn is not None:
            self._on_turn(report)
        return report.response

    def _approval_response(self, interrupts, thread_id: str) -> ApprovalRequiredResponse:
        """A paused run, in our contract: what is proposed, with which arguments, and what a person may decide."""
        pending = self._pending_request(interrupts)
        actions = [
            PendingAction(
                tool_name=action['name'],
                arguments=action['args'],  # LangChain says "args"; our contract says "arguments"
                description=action.get('description'),
                allowed_decisions=review['allowed_decisions'],
            )
            for action, review in zip(pending['action_requests'], pending['review_configs'], strict=True)
        ]
        return ApprovalRequiredResponse(thread_id=thread_id, pending_actions=actions)

    def _finish(self, state: dict, thread_id: str) -> TurnReport:
        """Turn a finished run into a response the service can stand behind."""
        messages = state['messages']
        evidence = collect_evidence(messages)  # what the tools did in this turn (app/evidence.py)
        answer = state.get('structured_response')  # cleared by the agent at every model call

        if answer is None:
            # No structured answer: the model replied in plain text, or a bound stopped the run.
            text = final_ai_text(messages)
            stop = ('deadline' if text == DEADLINE_MESSAGE
                    else 'call_limit' if text.startswith('Model call limits exceeded')
                    else 'no_structured_answer')
            message = FALLBACK_UNVERIFIED if stop == 'no_structured_answer' else FALLBACK_INCOMPLETE
            response = CompletedResponse(thread_id=thread_id, message=message, outcome='needs_human')
            return TurnReport(thread_id, response, evidence=evidence, stop_reason=stop,
                              problems=[f'no structured answer ({stop})'])

        problems = check_answer(answer, evidence)
        if problems:
            response = CompletedResponse(thread_id=thread_id, message=FALLBACK_UNVERIFIED, outcome='needs_human')
            return TurnReport(thread_id, response, answer=answer, evidence=evidence, problems=problems)
        sources = [SourceRef(id=s, title=evidence.retrieved.get(s, '')) for s in answer.cited_sources]
        response = CompletedResponse(thread_id=thread_id, message=answer.message,
                                     outcome=answer.outcome, sources=sources)
        return TurnReport(thread_id, response, answer=answer, evidence=evidence)
